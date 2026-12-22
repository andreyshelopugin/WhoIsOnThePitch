"""StatsBomb open data of the 2022 World Cup (competition 43, season 106) in raw_data/, the layout sb_preprocessor reads.

raw_data/competitions.json, matches/43/106.json, events/, lineups/, three-sixty/ for the 64 games, from
github.com/statsbomb/open-data. A file already on disk is not downloaded again.
"""
import json
import os
import shutil
import ssl
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from config import config

url = 'https://raw.githubusercontent.com/statsbomb/open-data/master/data'
raw = config.statsbomb['data']

competition_id, season_id = 43, 106

# python.org Python on macOS ships without root certificates (Install Certificates.command): certifi's, if installed
try:
    import certifi

    context = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    context = ssl.create_default_context()


def download(path: str) -> str:
    """One file of the open data into the raw folder, skipped if it is there already."""
    target = os.path.join(raw, path)
    os.makedirs(os.path.dirname(target), exist_ok=True)

    if not os.path.exists(target):
        with urllib.request.urlopen(f'{url}/{path}', context=context) as response, open(target, 'wb') as f:
            shutil.copyfileobj(response, f)

    return path


download('competitions.json')
download(f'matches/{competition_id}/{season_id}.json')

with open(os.path.join(raw, f'matches/{competition_id}/{season_id}.json')) as f:
    match_ids = [m['match_id'] for m in json.load(f)]

paths = [f'{folder}/{match_id}.json' for folder in ('events', 'lineups', 'three-sixty') for match_id in match_ids]

with ThreadPoolExecutor(8) as executor:
    for i, path in enumerate(executor.map(download, paths)):
        if (i + 1) % 32 == 0:
            print(f'{i + 1} / {len(paths)}', flush=True)

print(f'{len(match_ids)} games in {raw}')
