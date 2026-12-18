## post a completion notice after the package is published ##
## the address and credential come from the environment ##
import json
import os
import pathlib
import subprocess
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

REPO = pathlib.Path(__file__).resolve().parent.parent
SOURCE = 'qbelo'
ATTEMPTS = 3
## 503 means the notice was stored but a follow-up failed; retry the same body ##
RETRYABLE = {408, 429, 500, 502, 503, 504}


def week_coverage(last_full_week):
    '''
    package_meta last_full_week is the run's last completed week, "{season}_{week}".
    The notice uses that same week, not a later season-state read.
    '''
    season_s, week_s = str(last_full_week).split('_', 1)
    season = int(season_s)
    week = int(week_s)
    if season < 0 or week < 0:
        raise ValueError('last_full_week out of range: {0}'.format(last_full_week))
    return {
        'seasonWeek': {
            'lastCompletedSeason': season,
            'lastCompletedWeek': week,
        }
    }


def observation(last_full_week, version, checked_at):
    version = str(version).strip()
    if not version:
        raise ValueError('published version is empty')
    return {
        'source': SOURCE,
        'checkedAt': checked_at,
        'version': version,
        'coverage': week_coverage(last_full_week),
    }


def checked_at_now():
    '''UTC timestamp with millisecond precision.'''
    now = datetime.now(timezone.utc)
    return now.strftime('%Y-%m-%dT%H:%M:%S.') + '{0:03d}Z'.format(now.microsecond // 1000)


def published_version(repo):
    '''SHA of the commit that is already on the remote. Call this after push.'''
    sha = subprocess.check_output(
        ['git', '-C', str(repo), 'rev-parse', 'HEAD'],
        text=True,
    ).strip()
    if not sha:
        raise ValueError('git rev-parse returned an empty sha')
    return sha


def post_observation(url, secret, body):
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


def _disposition(raw):
    try:
        value = json.loads(raw).get('disposition')
    except (ValueError, AttributeError):
        return ''
    return value if isinstance(value, str) else ''


def report():
    '''
    Send the completion notice.

    Runs after the workflow push. If the run changed nothing, HEAD is still the
    last published commit and package_meta is unchanged: send that same version
    so a no-op check still counts as a completed check.
    '''
    url = os.environ['REPORT_URL']
    secret = os.environ['REPORT_TOKEN']

    with open(REPO / 'package_meta.json') as handle:
        meta = json.load(handle)
    body = observation(meta['last_full_week'], published_version(REPO), checked_at_now())

    for attempt in range(ATTEMPTS):
        try:
            status, raw = post_observation(url, secret, body)
        except Exception:
            print('report request failed ({0}/{1})'.format(attempt + 1, ATTEMPTS))
            if attempt == ATTEMPTS - 1:
                raise SystemExit(1)
            time.sleep(2 * (attempt + 1))
            continue
        if status == 200:
            print('report 200 {0}'.format(_disposition(raw)).rstrip())
            return
        print('report failed {0} ({1}/{2})'.format(status, attempt + 1, ATTEMPTS))
        if status not in RETRYABLE or attempt == ATTEMPTS - 1:
            raise SystemExit(1)
        time.sleep(2 * (attempt + 1))
