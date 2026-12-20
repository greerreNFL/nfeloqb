## read projected starters and post the completion notice ##
import json
import os
import pathlib
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

import pandas as pd

PACKAGE = pathlib.Path(__file__).resolve().parent.parent.parent
SOURCE = 'qbelo'
ATTEMPTS = 3
## 503 means the notice was stored but a follow-up failed; retry the same body ##
RETRYABLE = {408, 429, 500, 502, 503, 504}


class ExternalClient():
    ## HTTP for the starter read and the completion notice ##
    ## each call reads the env it needs. the two workflow steps do not share a process ##

    def read_projected_starters(self, season_week):
        ## GET PROJECTED_STARTERS_URL?seasonWeek= and return one row per team ##
        request = urllib.request.Request(
            '{0}?seasonWeek={1}'.format(os.environ['PROJECTED_STARTERS_URL'], season_week),
            headers={
                'Authorization': 'Bearer {0}'.format(os.environ['REPORT_TOKEN']),
                'Accept': 'application/json',
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            body = json.loads(response.read().decode())
        rows = []
        for starter in body['starters']:
            rows.append({
                'team': starter['team'],
                'player_id': starter['gsisId'],
                'player_display_name': starter['displayName'],
                'draft_number': starter['draftNumber'],
                'last_updated': starter['updatedAt'],
                'starter_certainty': starter['startProbability'],
            })
        return pd.DataFrame(rows)

    def report(self):
        ## POST the completion notice for the published package ##
        url = os.environ['REPORT_URL']
        secret = os.environ['REPORT_TOKEN']
        with open(PACKAGE / 'package_meta.json') as handle:
            meta = json.load(handle)
        body = self.observation(meta['last_full_week'], self.published_version(), self.checked_at())
        for attempt in range(ATTEMPTS):
            try:
                status, raw = self.post(url, secret, body)
            except Exception:
                print('report request failed ({0}/{1})'.format(attempt + 1, ATTEMPTS))
                if attempt == ATTEMPTS - 1:
                    raise SystemExit(1)
                time.sleep(2 * (attempt + 1))
                continue
            if status == 200:
                print('report 200 {0}'.format(self.disposition(raw)).rstrip())
                return
            print('report failed {0} ({1}/{2})'.format(status, attempt + 1, ATTEMPTS))
            if status not in RETRYABLE or attempt == ATTEMPTS - 1:
                raise SystemExit(1)
            time.sleep(2 * (attempt + 1))

    def post(self, url, secret, body):
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={
                'Authorization': 'Bearer {0}'.format(secret),
                'Content-Type': 'application/json',
                'Accept': 'application/json',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as error:
            return error.code, error.read().decode()

    def observation(self, last_full_week, version, checked_at):
        season_s, week_s = str(last_full_week).split('_', 1)
        return {
            'source': SOURCE,
            'checkedAt': checked_at,
            'version': version,
            'coverage': {
                'seasonWeek': {
                    'lastCompletedSeason': int(season_s),
                    'lastCompletedWeek': int(week_s),
                }
            },
        }

    def checked_at(self):
        now = datetime.now(timezone.utc)
        return now.strftime('%Y-%m-%dT%H:%M:%S.') + '{0:03d}Z'.format(now.microsecond // 1000)

    def published_version(self):
        sha = subprocess.check_output(
            ['git', '-C', str(PACKAGE), 'rev-parse', 'HEAD'],
            text=True,
        ).strip()
        if not sha:
            raise ValueError('git rev-parse returned an empty sha')
        return sha

    def disposition(self, raw):
        try:
            value = json.loads(raw).get('disposition')
        except (ValueError, AttributeError):
            return ''
        return value if isinstance(value, str) else ''
