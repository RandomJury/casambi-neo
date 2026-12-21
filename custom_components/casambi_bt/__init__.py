"""The Casambi Bluetooth integration."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
import contextlib
import logging
import time
from pathlib import Path
from typing import Final

from CasambiBt import Casambi, Group, Scene, Unit, UnitControlType
from CasambiBt.errors import AuthenticationError, BluetoothError, NetworkNotFoundError

from bleak_retry_connector import clear_cache

from homeassistant.components import bluetooth
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_ADDRESS, CONF_PASSWORD
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady
from homeassistant.helpers.httpx_client import get_async_client

from .const import DOMAIN, PLATFORMS

_LOGGER: Final = logging.getLogger(__name__)

# A connect (BLE connect + key exchange + auth) that takes longer than this is
# considered hung. Without a limit a hung connect holds the reconnect lock
# forever and unloading the integration never finishes.
CONNECT_TIMEOUT: Final = 60
# Upper bound for a clean disconnect before we give up and move on.
DISCONNECT_TIMEOUT: Final = 10
# Delay before the first reconnect after an unexpected disconnect.
RECONNECT_DELAY: Final = 30
# If no Bluetooth advertisement triggers a reconnect, retry on this interval.
RECONNECT_RETRY_INTERVAL: Final = 120
# Advertisements can arrive every second; don't retry more often than this.
MIN_ATTEMPT_INTERVAL: Final = 30


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Casambi Bluetooth from a config entry."""
    api = CasambiApi(hass, entry, entry.data[CONF_ADDRESS], entry.data[CONF_PASSWORD])
    try:
        await api.connect()
    except BaseException:
        # Make sure nothing is left behind (callbacks, half-open BLE link)
        # so the next setup retry starts from a clean state.
        await api.shutdown()
        raise

    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = api
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)

    casa_api: CasambiApi | None = hass.data.get(DOMAIN, {}).get(entry.entry_id)
    if casa_api is not None:
        # Always shut down, even if a platform failed to unload. Otherwise the
        # BLE connection and reconnect tasks keep running and the next setup
        # fights with them.
        await casa_api.shutdown()
        hass.data[DOMAIN].pop(entry.entry_id, None)

    return unload_ok


def get_cache_dir(hass: HomeAssistant) -> Path:
    """Return the cache dir that should be used by CasambiBt."""
    conf_path = Path(hass.config.config_dir)
    return conf_path / ".storage" / DOMAIN


class CasambiApi:
    """Defines a Casambi API."""

    def __init__(
        self,
        hass: HomeAssistant,
        conf_entry: ConfigEntry,
        address: str,
        password: str,
    ) -> None:
        """Initialize a Casambi API."""

        self.hass = hass
        self.conf_entry = conf_entry
        self.address = address
        self.password = password
        self.casa: Casambi = Casambi(get_async_client(hass), get_cache_dir(hass))

        self._callback_map: dict[int, list[Callable[[Unit], None]]] = {}
        self._cancel_bluetooth_callback: Callable[[], None] | None = None
        self._connect_lock = asyncio.Lock()
        self._reconnect_task: asyncio.Task[None] | None = None
        self._shutting_down = False
        self._last_attempt = 0.0

        # Register library callbacks exactly once. The original code registered
        # them on every (re)connect, so after a few reconnects every state change
        # and every disconnect was delivered several times.
        self.casa.registerDisconnectCallback(self._casa_disconnect)
        self.casa.registerUnitChangedHandler(self._unit_changed_handler)

    # ------------------------------------------------------------------ connect

    async def connect(self) -> None:
        """Connect to the Casambi network. Raises HA config entry exceptions."""
        if self._shutting_down:
            return

        async with self._connect_lock:
            if self._shutting_down:
                return
            await self._connect_locked()

        # Only register the bluetooth callback after the first connection.
        # Otherwise we get an immediate callback and attempt two connections at once.
        if self._cancel_bluetooth_callback is None and not self._shutting_down:
            self._cancel_bluetooth_callback = bluetooth.async_register_callback(
                self.hass,
                self._bluetooth_callback,
                {"address": self.address, "connectable": True},
                bluetooth.BluetoothScanningMode.ACTIVE,
            )

    async def _connect_locked(self) -> None:
        device = bluetooth.async_ble_device_from_address(
            self.hass, self.address, connectable=True
        )
        if not device:
            raise ConfigEntryNotReady(
                f"Network with address {self.address} wasn't found"
            )

        try:
            async with asyncio.timeout(CONNECT_TIMEOUT):
                await self.casa.connect(device, self.password)
        except AuthenticationError as err:
            await self._safe_disconnect()
            raise ConfigEntryAuthFailed(
                f"Failed to authenticate to network {self.address}"
            ) from err
        except NetworkNotFoundError as err:
            await self._safe_disconnect()
            raise ConfigEntryNotReady(
                f"Network with address {self.address} wasn't found"
            ) from err
        except TimeoutError as err:
            await self._safe_disconnect()
            await self._clear_gatt_cache(err)
            raise ConfigEntryNotReady(
                f"Timed out connecting to {self.address} after {CONNECT_TIMEOUT}s"
            ) from err
        except BluetoothError as err:
            await self._safe_disconnect()
            await self._clear_gatt_cache(err)
            raise ConfigEntryNotReady("Failed to use bluetooth") from err
        except asyncio.CancelledError:
            await self._safe_disconnect()
            raise
        except Exception as err:  # pylint: disable=broad-except
            # The original raised ConfigEntryError here, which is a permanent
            # failure: HA stops retrying and the integration looks "crashed".
            # Almost every unexpected error here is a flaky BLE link, so retry.
            _LOGGER.warning(
                "Unexpected error connecting to %s, will retry", self.address,
                exc_info=True,
            )
            await self._safe_disconnect()
            await self._clear_gatt_cache(err)
            raise ConfigEntryNotReady(
                f"Unexpected error connecting to {self.address}: {err}"
            ) from err

        _LOGGER.info("Connected to Casambi network %s", self.address)

    async def _clear_gatt_cache(self, err: BaseException) -> None:
        """Drop BlueZ's cached GATT services for the device.

        BlueZ caches the device's services. When that cache goes stale, reads
        fail with `org.freedesktop.DBus.Error.UnknownObject ... ReadValue ...
        doesn't exist` on every attempt, forever. Clearing the cache makes the
        next connect rediscover the services.
        """
        _LOGGER.info(
            "Clearing Bluetooth service cache for %s after error: %s",
            self.address, err,
        )
        try:
            async with asyncio.timeout(DISCONNECT_TIMEOUT):
                await clear_cache(self.address)
        except asyncio.CancelledError:
            raise
        except Exception:  # pylint: disable=broad-except
            _LOGGER.debug("Failed to clear cache for %s", self.address, exc_info=True)

    async def _safe_disconnect(self) -> None:
        """Disconnect from the library, never hanging and never raising."""
        try:
            async with asyncio.timeout(DISCONNECT_TIMEOUT):
                await self.casa.disconnect()
        except TimeoutError:
            _LOGGER.warning("Timed out disconnecting from %s", self.address)
        except asyncio.CancelledError:
            raise
        except Exception:  # pylint: disable=broad-except
            # Includes the AttributeError workaround for upstream issue #26.
            _LOGGER.debug("Error during disconnect", exc_info=True)

    # --------------------------------------------------------------- shutdown

    async def shutdown(self) -> None:
        """Stop reconnecting and disconnect. Bounded in time; never raises."""
        self._shutting_down = True

        if self._cancel_bluetooth_callback is not None:
            self._cancel_bluetooth_callback()
            self._cancel_bluetooth_callback = None

        # We don't want to be informed about disconnects initiated by us.
        with contextlib.suppress(ValueError):
            self.casa.unregisterDisconnectCallback(self._casa_disconnect)

        # Cancel an in-flight reconnect. This is what fixes the endless
        # "unloading" state: previously unload waited for the reconnect lock,
        # and a hung reconnect never released it.
        task = self._reconnect_task
        self._reconnect_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                async with asyncio.timeout(DISCONNECT_TIMEOUT):
                    await task

        await self._safe_disconnect()

        with contextlib.suppress(ValueError):
            self.casa.unregisterUnitChangedHandler(self._unit_changed_handler)

    # Kept for compatibility with any code calling the old name.
    async def disconnect(self) -> None:
        """Alias for shutdown()."""
        await self.shutdown()

    # -------------------------------------------------------------- reconnect

    def _schedule_reconnect(self, delay: float) -> None:
        if self._shutting_down:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return  # one reconnect loop at a time
        self._reconnect_task = self.conf_entry.async_create_background_task(
            self.hass, self._reconnect_loop(delay), "casambi_bt reconnect"
        )

    async def _reconnect_loop(self, delay: float) -> None:
        await asyncio.sleep(delay)
        while not self._shutting_down and not self.casa.connected:
            _LOGGER.debug("Attempting reconnect to %s", self.address)
            self._last_attempt = time.monotonic()
            await self._safe_disconnect()  # start from a clean state
            try:
                await self.connect()
            except asyncio.CancelledError:
                raise
            except Exception as err:  # pylint: disable=broad-except
                _LOGGER.debug("Reconnect failed (%s). This is not unusual.", err)
            if self.casa.connected:
                return
            await asyncio.sleep(RECONNECT_RETRY_INTERVAL)

    async def try_reconnect(self) -> None:
        """Reconnect now (kept for compatibility)."""
        self._schedule_reconnect(0)

    @callback
    def _casa_disconnect(self) -> None:
        _LOGGER.info("Disconnected from Casambi network %s", self.address)
        self._schedule_reconnect(RECONNECT_DELAY)

    @callback
    def _bluetooth_callback(
        self,
        service_info: bluetooth.BluetoothServiceInfoBleak,
        _change: bluetooth.BluetoothChange,
    ) -> None:
        # Device advertised while we're disconnected: reconnect right away
        # instead of waiting for the retry timer.
        if (
            not self._shutting_down
            and not self.casa.connected
            and service_info.connectable
            and not self._connect_lock.locked()
            and time.monotonic() - self._last_attempt >= MIN_ATTEMPT_INTERVAL
        ):
            if self._reconnect_task is not None and not self._reconnect_task.done():
                # A loop is sleeping between retries; restart it immediately.
                self._reconnect_task.cancel()
                self._reconnect_task = None
            self._schedule_reconnect(0)

    # ------------------------------------------------------------------ data

    @property
    def available(self) -> bool:
        """Return True if the controller is available."""
        return self.casa.connected

    def get_units(
        self, control_types: list[UnitControlType] | None = None
    ) -> Iterable[Unit]:
        """Return all units in the network optionally filtered by control type."""

        if not control_types:
            return self.casa.units

        return filter(
            lambda u: any(uc.type in control_types for uc in u.unitType.controls),  # type: ignore[arg-type]
            self.casa.units,
        )

    def get_groups(self) -> Iterable[Group]:
        """Return all groups in the network."""
        return self.casa.groups

    def get_scenes(self) -> Iterable[Scene]:
        """Return all scenes in the network."""
        return self.casa.scenes

    def register_unit_updates(self, unit: Unit, c: Callable[[Unit], None]) -> None:
        """Register a callback for unit updates."""
        self._callback_map.setdefault(unit.deviceId, []).append(c)

    def unregister_unit_updates(self, unit: Unit, c: Callable[[Unit], None]) -> None:
        """Unregister a callback for unit updates. Tolerates unknown callbacks."""
        callbacks = self._callback_map.get(unit.deviceId)
        if callbacks and c in callbacks:
            callbacks.remove(c)

    @callback
    def _unit_changed_handler(self, unit: Unit) -> None:
        for c in list(self._callback_map.get(unit.deviceId, ())):
            try:
                c(unit)
            except Exception:  # pylint: disable=broad-except
                # One broken entity must not take down the whole update path.
                _LOGGER.exception("Error handling update for unit %s", unit.deviceId)
