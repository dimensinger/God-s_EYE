"""Create a fresh server installation; existing accounts are never overwritten."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--install-service',action='store_true');a=p.parse_args()
    if sys.platform!='linux':raise SystemExit('The compute server requires Linux x86_64 and NVIDIA CUDA.')
    subprocess.run([sys.executable,str(ROOT/'tools/verify_repository.py'),'--assets'],check=True)
    for name in ['.venv/bin/python','.media/bin/python']:
        if not (ROOT/name).is_file():raise FileNotFoundError('Create the environment first: '+name)
    registry=ROOT/'team_service/state/accounts.json'
    settings=ROOT/'deployment/server-settings.json'
    if not settings.is_file():raise FileNotFoundError('Copy deployment/server-settings.example.json and set your SSH connection first.')
    config=json.loads(settings.read_text());
    if config.get('remote_port')!=8790:raise ValueError('The frozen SSH forwarding restrictions require remote_port=8790.')
    env=dict(os.environ,GODSEYE_DEVICE='cuda');python=ROOT/'.venv/bin/python'
    if not registry.exists():
        subprocess.run([str(python),str(ROOT/'deployment/launcher.py'),'init-admin'],cwd=ROOT,env=env,check=True)
        print('Administrator invitation:',ROOT/'team_service/state/administrator.invite.json')
    else:print('Existing account registry preserved; no credentials regenerated.')
    if a.install_service:
        folder=Path.home()/'.config/systemd/user';folder.mkdir(parents=True,exist_ok=True)
        unit=(ROOT/'deployment/godseye-team.service.in').read_text().replace('@ROOT@',str(ROOT))
        target=folder/'godseye-team.service'
        if target.exists() and target.read_text()!=unit:raise FileExistsError('Existing service differs; review it before replacement: '+str(target))
        target.write_text(unit);subprocess.run(['systemctl','--user','daemon-reload'],check=True)
        subprocess.run(['systemctl','--user','enable','--now','godseye-team.service'],check=True)
    else:print('Start with:',python,ROOT/'deployment/launcher.py','serve')

if __name__=='__main__':main()

