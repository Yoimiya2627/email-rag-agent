"""Process-local warm-up state; liveness never implies model/network readiness."""
import threading
import time

from core.state_machines import READINESS_ACTIVE_OR_DONE_STATES, READINESS_MACHINE


class Readiness:
    def __init__(self):
        self._lock = threading.Lock()
        self._state = {'status':'cold','components':{},'error_code':None}

    def snapshot(self):
        with self._lock:
            return {**self._state,'components':dict(self._state['components']),
                    'provider_network_verified':False,'scope':'this_api_process'}

    def start(self, initializer):
        with self._lock:
            if self._state['status'] in READINESS_ACTIVE_OR_DONE_STATES:
                return False
            READINESS_MACHINE.validate_transition(self._state['status'], 'warming', action='start_warmup')
            self._state = {'status':'warming','components':{},'error_code':None}
        def run():
            started = time.monotonic()
            try:
                components = initializer()
                with self._lock:
                    READINESS_MACHINE.validate_transition(self._state['status'], 'ready', action='warmup_succeeded')
                    self._state.update(status='ready',components=components,
                        elapsed_seconds=round(time.monotonic()-started,3))
            except Exception as exc:
                with self._lock:
                    READINESS_MACHINE.validate_transition(self._state['status'], 'failed', action='warmup_failed')
                    self._state.update(status='failed',error_code=type(exc).__name__,
                        elapsed_seconds=round(time.monotonic()-started,3))
        try:
            threading.Thread(target=run,daemon=True,name='email-agent-warmup').start()
        except Exception as exc:
            with self._lock:
                READINESS_MACHINE.validate_transition(self._state['status'], 'failed', action='warmup_failed')
                self._state.update(status='failed',error_code=type(exc).__name__)
            raise
        return True
