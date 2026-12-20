import sys
import nfeloqb

if sys.argv[1] == 'run':
    nfeloqb.run()

if sys.argv[1] == 'run_now':
    nfeloqb.run(force_run=True)

if sys.argv[1] == 'report':
    from nfeloqb.nfeloqb.Resources.external_client import ExternalClient
    ExternalClient().report()