## wrapper for running the pacakge ##
## import modules ##
import pathlib
import json
import datetime
import pandas as pd

## get games for last played ##
import nfelodcm as dcm

## import resources ##
from .Resources import *
from .DataModels import ModelConfig

## import env ##
from dotenv import load_dotenv

try:
    env_path = '{0}/.env'.format(
        pathlib.Path(__file__).parent.parent.resolve()
    )
    load_dotenv(env_path)
except Exception as e:
    ## if running as action, these will already be in env ##
    pass

def run(model_only=False, force_run=False):
    ## load configs and meta ##
    config = None
    meta = None
    package_folder = pathlib.Path(__file__).parent.parent.resolve()
    config = ModelConfig.from_file('{0}/model_config.json'.format(package_folder))
    with open('{0}/package_meta.json'.format(package_folder)) as fp:
        meta = json.load(fp)
    last_package_update = meta['last_updated']
    last_package_week = meta['last_full_week']
    ## get last full week ##
    last_full_season, last_full_week = dcm.get_season_state()
    last_full_week = '{0}_{1}'.format(last_full_season, last_full_week)
    ## load data ##
    data = DataLoader()
    ## same week EloConstructor.get_next_games will use ##
    unplayed = data.games[pd.isnull(data.games['result'])].sort_values(
        by=['season', 'week', 'gameday']
    )
    projected_starters = None
    last_starter_change = None
    if len(unplayed) > 0:
        season_week = '{0}_{1}'.format(int(unplayed.iloc[0]['season']), int(unplayed.iloc[0]['week']))
        projected_starters = ExternalClient().read_projected_starters(season_week)
        last_starter_change = pd.to_datetime(projected_starters['last_updated'], errors='coerce', utc=True).max()
    ## see if update is required ##
    if last_package_update is not None and not force_run and last_starter_change is not None:
        if last_starter_change < pd.to_datetime(last_package_update, utc=True) and last_full_week == last_package_week:
            return None
    ## run model ##
    print('Running QB model...')
    model = QBModel(data.model_df, config)
    model.run_model()
    if model_only:
        return model
    ## run elo model ##
    print('Running Elo model...')
    elo = Elo(
        data.games,
        pd.DataFrame(model.data)
    )
    elo.run()
    ## construct elo file ##
    constructor = EloConstructor(
        data.games,
        model,
        projected_starters,
        elo,
        package_folder
    )
    constructor.construct_elo_file()
    ## save flattened qb and team data ##
    pd.DataFrame(model.data_team).sort_values(
        by=['team', 'season', 'week'],
        ascending=[True, True, True]
    ).reset_index(drop=True).to_csv(
        '{0}/Other Data/defensive_adjustments.csv'.format(package_folder),
        index=False
    )
    ## save flattened qb records ##
    pd.DataFrame(model.qb_records).to_csv(
        '{0}/Other Data/weekly_qb_states.csv'.format(package_folder),
        index=False
    )
    ## save meta data ##
    meta_constructor = MetaConstructor(
        players=data.db['players'],
        elo_file=constructor.new_file
    )
    ## update the last updated timestamp ##
    with open('{0}/package_meta.json'.format(package_folder), 'w') as fp:
        json.dump(
            {
                'last_updated' : datetime.datetime.utcnow().isoformat() + 'Z',
                'last_full_week' : last_full_week
            },
            fp
        )
