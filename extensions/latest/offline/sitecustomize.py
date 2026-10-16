"""Task-scoped fail-closed Python network audit guard.

Loaded by Python site initialization, before third-party imports. This does not
change OS/firewall/platform permissions, redirect requests, hide telemetry code,
or disable the platform's independent network checks. Native C networking outside
CPython audit events is NOT claimed to be covered: official runtime telemetry
switches and the platform restrictions remain required.
"""
import os
import sys
import json
import time

if os.environ.get('YYF_OFFLINE_ENFORCE') == '1':
    log_path = os.environ.get('YYF_OFFLINE_LOG')
    if not log_path or not os.path.isabs(log_path):
        raise RuntimeError('Offline guard requires absolute YYF_OFFLINE_LOG')

    def record(event, target, status):
        payload = {'pid': os.getpid(), 'event': event, 'target': str(target),
                   'status': status, 'timestamp': time.time()}
        descriptor = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(descriptor, (json.dumps(payload) + '\n').encode())
        finally:
            os.close(descriptor)

    def deny(event, args):
        if event == 'yyf.offline_guard.verify':
            raise PermissionError('YYF offline audit hook active')
        blocked = False
        target = None
        if event == 'socket.__new__':
            # args: socket instance, family, type, protocol. AF_UNIX=1 remains
            # permitted for local process coordination; all IP/unknown families
            # are rejected before a Python socket is created.
            family = args[1] if len(args) > 1 else None
            blocked = family != 1
            target = 'family=' + str(family)
        elif event in ('socket.getaddrinfo', 'socket.gethostbyname',
                       'socket.gethostbyaddr', 'socket.getnameinfo'):
            blocked = True
            target = args[0] if args else None
        elif event in ('socket.connect', 'socket.sendto', 'socket.sendmsg'):
            sock = args[0] if args else None
            blocked = True  # No named connections, including local proxy sockets
            target = args[1:] if len(args) > 1 else None
        if blocked:
            record(event, target, 'blocked_before_network_operation')
            raise PermissionError('YYF offline guard blocked ' + event)

    sys.addaudithook(deny)
    record('offline_guard.ready', 'Python IP creation/DNS/connect/sendto/sendmsg blocked; AF_UNIX creation remains allowed', 'active')
    os.environ['YYF_OFFLINE_GUARD_ACTIVE'] = str(os.getpid())
