from expected_skill import compute,pd,Path
pd.testing.assert_frame_equal(compute(Path('.')),pd.read_csv('support/point.csv'),atol=1e-9,rtol=1e-8,check_dtype=False)
print('Paired analytical sensitivity verified.')
