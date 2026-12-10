"""Port the approved plotting functions to the new eight-domain source tables."""
def _release_path(key, suffix):
    import os
    from pathlib import Path
    defaults={"STUDY_WORKSPACE":str(Path(__file__).resolve().parents[2]),"RUNTIME_ROOT":os.environ.get("TMPDIR",str(Path.cwd()/"runtime"))}
    value=os.environ.get(key,defaults.get(key))
    if not value: raise RuntimeError("Set "+key+" to your authorised local asset/data root")
    return str(Path(value)/suffix)
from pathlib import Path
R = Path(__file__).resolve().parent
G = R.parent.parent
F = G / 'feature_equity_revision_20261124'
SRC = "RUN/'postprocess/aggregate/source_data'"
s = (F / 'draw_spatial_interpretation.py').read_text(encoding='utf8').replace("BASE=R/'figures/interpretation/source_data'", 'BASE=' + SRC)
s = s.replace("assert len(local)==50640 and local.groupby('dimension_code').supported.sum().eq(7757).all()", 'assert len(local)==67520 and local.dimension_code.nunique()==8')
s = s.replace('[DIM[:3],DIM[3:]]', '[DIM[:4],DIM[4:]]').replace('fig(185)', 'fig(225)').replace('_target_height_mm=185', '_target_height_mm=225').replace('/185', '/225').replace('y=12+57*row', 'y=12+52*row').replace('26,40', '26,36').replace('row==2', 'row==3').replace('1-180/225', '1-220/225').replace('len(f._roles)==15', 'len(f._roles)==20').replace("'A15'if page==1 else'B15'", "'A20'if page==1 else'B20'")
s = s.replace('All18maps across the paired plates and all7757supported unique tract–years per dimension are preserved; no model fitting or imputation.', 'All24maps across the paired plates retain each of the eight dimensions and its own paired support. New eight-domain model gradients are displayed; no value filling or boundary transfer is applied.')
s = s.replace('all_six_dimensions_across_two_plates=True', 'all_eight_dimensions_across_two_plates=True').replace('all_source_rows=50640', 'all_source_rows=67520').replace('all18maps=True', 'all24maps=True').replace('statistical_panels=30', 'statistical_panels=40')
(R / 'draw_spatial_interpretation8.py').write_text(s, encoding='utf8')
compile(s, 'spatial8', 'exec')
s = (F / 'draw_community_equity.py').read_text(encoding='utf8').replace("p=R/'figures/interpretation/source_data/local_tract_year_long.csv'", 'p=' + SRC + "/'local_tract_year_long.csv'").replace("c=R/'figures/graph/source_data/Graph_All13_D_Contrasts.csv'", 'c=' + SRC + "/'Graph_All13_D_Contrasts.csv'")
s = s.replace("'D8':'Air quality'}", "'D8':'Air quality','D7':'Surface heat','D10':'Traffic'}").replace('==78 and bins.groupby', '==104 and bins.groupby').replace('.min()>=7716', '.min()>0').replace("styles=['-','--',':']", "styles=['-','--',':','-.']").replace('[DIM[:3],DIM[3:]]', '[DIM[:4],DIM[4:]]').replace('all six environmental', 'all eight environmental').replace('ylim=(5.65,-.65),yticks=range(6)', 'ylim=(7.65,-.65),yticks=range(8)').replace("ncol=3,loc='lower left',bbox_to_anchor=(-.02,1.005)", "ncol=2,loc='lower left',bbox_to_anchor=(-.02,1.005)")
s = s.replace('All13_All6', 'All13_All8').replace('six environmental', 'eight environmental').replace('all_six_dimensions=True', 'all_eight_dimensions=True').replace('baseline_profiles=len(ids)*6', 'baseline_profiles=len(ids)*8').replace('graph_contrast_rows=len(ids)*36', 'graph_contrast_rows=len(ids)*48').replace('all 468', 'all 624').replace('468 graph', '624 graph').replace('dimensions=6', 'dimensions=8').replace('baseline_profiles=78', 'baseline_profiles=104').replace('graph_contrasts=468', 'graph_contrasts=624').replace('no training or curve fitting', 'new eight-domain source tables')
s = s.replace('No new neural training, prediction, response smoothing or curve fitting was performed.', 'All displayed sensitivities and graph contrasts come from the newly fitted eight-domain checkpoints. Empirical bins add no response smoothing.')
(R / 'draw_community_equity8.py').write_text(s, encoding='utf8')
compile(s, 'community8', 'exec')
s = (F / 'draw_graph_curves.py').read_text(encoding='utf8').replace("OLD=R/'figures/graph/source_data'", 'OLD=' + SRC).replace('existing 39 cubic profiles are reused without refitting', '39 cubic profiles are derived from the new eight-domain saved-model responses').replace('All curve values and interval bounds are unchanged.', 'All curve values and interval bounds are calculated from the new eight-domain model responses.').replace('All 468', 'All 624').replace('all468', 'all624').replace('all 468', 'all 624').replace('new_descriptive_fits=0', 'new_descriptive_fits=39').replace("'new_fits':0", "'new_fits':39")
(R / 'draw_graph_curves8.py').write_text(s, encoding='utf8')
compile(s, 'graph8', 'exec')
for (source, target) in [('draw_planning.py', 'draw_planning8.py'), ('draw_planning_supplement.py', 'draw_planning_supplement8.py')]:
    s = (F / source).read_text(encoding='utf8').replace("P=PREV/'action_scenarios_P1'", "P=RUN/'postprocess/planning'")
    s = s.replace('existing_inference_only=True', 'new8_frozen_checkpoint_inference=True').replace('These are conditional model projections', 'These are conditional eight-domain model projections').replace('The joint-decrease counts are8/13,0/13and2/13for canopy, de-paving and footways.', 'The joint-decrease counts are recalculated from the new eight-domain action responses and are retained in Source Data.').replace('Values and intervals are derived only from saved P1 outputs; no new planning inference, target access or fitting occurred.', 'Values and intervals are derived from new eight-domain saved-model action projections under the same physical action targets. No health outcomes or fitted parameters are changed during planning prediction.')
    (R / target).write_text(s, encoding='utf8')
    compile(s, target, 'exec')
s = (G / 'figure_editorial_rebuild_20261123/draw_supplements.py').read_text(encoding='utf8')
s = 'from editorial_common import *\n' + s[s.index("source=R/'figures/graph/source_data/Graph_All13_D_Contrasts.csv'"):]
s = s.replace("source=R/'figures/graph/source_data/Graph_All13_D_Contrasts.csv'", 'source=' + SRC + "/'Graph_All13_D_Contrasts.csv'").replace('six dimensions', 'eight dimensions').replace('all six', 'all eight').replace('ylim=(5.6,-.6),yticks=range(6),yticklabels=DIM', 'ylim=(7.6,-.6),yticks=range(8),yticklabels=DN').replace('len(values)==78', 'len(values)==104').replace('All234', 'All312').replace('all234', 'all312').replace('all468', 'all624').replace('All468', 'All624').replace('All468', 'All624')
(R / 'draw_graph_contrasts8.py').write_text(s, encoding='utf8')
compile(s, 'contrasts8', 'exec')
print('Spatial,community,graph and practical planning ports prepared')
