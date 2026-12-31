from stats import run,Path,pd
pd.testing.assert_frame_equal(run(Path('.'),Path('issuance/daily.csv')),pd.read_csv('issuance/summary.csv'),check_dtype=False,atol=1e-10,rtol=1e-9)
print('Output-size sensitivity verified for both reference calculations.')

from events import compute
pd.testing.assert_frame_equal(compute(Path('.')),pd.read_csv('issuance/event_summary.csv'),check_dtype=False,atol=1e-10,rtol=1e-9)
print('Exceedance frequency and binary scores checked.')
