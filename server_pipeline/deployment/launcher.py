"""Configurable service entry around the unchanged deployed team gateway."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'team_service'))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['serve','init-admin'],default='serve',nargs='?');a=p.parse_args()
    from paths import activate
    activate()
    settings=json.loads((ROOT/'deployment/server-settings.json').read_text())
    required={'host','port','ssh_user','remote_port'}
    if not required<=settings.keys() or set(settings)-required:raise ValueError('Invalid server connection settings')
    import team_service as T
    original=T.create_account
    def create_account(*args,**kwargs):
        invite=original(*args,**kwargs);invite.update(settings);return invite
    T.create_account=create_account
    if a.action=='init-admin':
        if T.accounts():raise RuntimeError('Existing accounts preserved; administrator already exists')
        T.write(T.STATE/'administrator.invite.json',T.create_account('管理员',admin=True))
        print('Administrator invitation created in protected state directory.')
    else:
        T.verify_frozen()
        try:T.ThreadingHTTPServer(('127.0.0.1',int(settings['remote_port'])),T.Handler).serve_forever()
        finally:
            for process in T.PROCESSES.values():
                if process.poll() is None:process.terminate()

if __name__=='__main__':main()
