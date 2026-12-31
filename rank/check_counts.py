"""Verify stored count histograms and original reversal totals without station inputs.

Run with the restored or light archive: python -B rank/check_counts.py
The check uses rank/results, package/tables, models and external/reference.
For a resampling replay with the raw inputs restored, see README.md.
"""
from pathlib import Path
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parent
archive = folder.parent
def verify(root=archive, path=folder/'results'):
    data = pd.read_csv(path/'rank_sensitivity.csv')
    hist = pd.read_csv(path/'rank_histogram.csv')
    keys = ['archive','lead','fit']
    assert len(data)==8 and len(hist)==8*101
    assert not data.duplicated(keys).any() and not hist.duplicated(keys+['count']).any()
    for row in data.itertuples():
        h = row.lead
        fit = row.fit
        year = row.archive
        group = hist[(hist.archive==year)&(hist.lead==h)&(hist.fit==fit)].sort_values('count')
        np.testing.assert_array_equal(group['count'],np.arange(101))
        assert row.resamples==5000 and row.max_replay_error_mm<1.e-9
        assert group.reversal_frequency.iloc[0]==row.no_reversal
        assert group.reversal_frequency.iloc[100]==row.all_reversed
        for name,frequency in [('reversals',group.reversal_frequency),('loss_increases',group.loss_increase_frequency)]:
            assert (frequency>=0).all() and frequency.sum()==5000
            for pct in (5,25,50,75,95):
                assert np.searchsorted(np.cumsum(frequency.to_numpy()),50*pct)==getattr(row,f'{name}_q{pct}')
        if year=='WB2021':
            scores = pd.read_csv(root/'external/reference/scores.csv')
            scores = scores[(scores.archive=='WB2021')&(scores.lead==h)&(scores['mode']=='plan')&(scores.fit==fit)].set_index('metric')
            expected = scores.at['Dadj','reverse']
            overall = scores.at['CSG','full']
            draws = pd.read_csv(root/'external/reference/draw_stats.csv')
            losses = draws[(draws.archive=='WB2021')&(draws.lead==h)&(draws['mode']=='plan')&(draws.fit==fit)].loss
        else:
            assert year=='EUPP1718'
            if fit=='frozen':
                scores = pd.read_csv(root/'package/tables/unrestricted.csv')
                expected = scores[(scores.lead==h)&(scores.removed=='none')].opposite_to_full.item()
                results = root/'package/inputs_local/results'
                models = pd.read_csv(results/'model_scores.csv')
                overall = models[(models.lead==h)&(models.model=='M2')].twcrps_mm.item()
                draws = pd.read_csv(results/'member_subset_scores.csv')
                losses = draws[(draws.lead==h)&(draws.design=='original_unrestricted')].m2
            else:
                assert fit=='report'
                scores = pd.read_csv(root/'models/direct_rank.csv')
                expected = scores[(scores.lead==h)&(scores.rule=='report')&(scores['sample']=='all')&(scores.design=='original_unrestricted')&(scores.convention=='adj')].reversals.item()
                models = pd.read_csv(root/'models/direct_contrasts.csv')
                overall = models[(models.lead==h)&(models.rule=='report')&(models.contrast=='M2_vs_adjusted')&(models.score=='twcrps')].first_mm.item()
                draws = pd.read_csv(root/'models/direct_subsets.csv')
                losses = draws[(draws.lead==h)&(draws.rule=='report')&(draws.design=='original_unrestricted')&(draws['sample']=='all')].m2_mm
        assert row.reversals==expected and len(losses)==100 and (losses>overall).sum()==row.loss_increases
        assert abs(row.loss_change - (losses.mean()-overall))<1.e-9
    print('Checked 8 original scores, counts and 16 histograms of 5000 paired weather resamples.')

if __name__=='__main__':
    verify()
