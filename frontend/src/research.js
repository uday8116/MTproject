/** Constants for the MTproject front end. All accuracy figures are loaded live from the local API
 * (/api/v1/evaluation), which reads them from the results CSV files. Nothing is typed in here. */
export const BENCHMARK_SOURCE = 'https://github.com/uday8116/MTproject/blob/main/docs/phase7b-accuracy-improvement.md';
export const METHOD_LABELS = {
  lightgbm: 'LightGBM re-ranker (our model)',
  baseline: 'Information-content baseline',
};
export const EVIDENCE_STATUS = [
  { value: 'confirmed_present', label: 'Confirmed present' },
  { value: 'suspected_present', label: 'Suspected present' },
  { value: 'confirmed_absent', label: 'Confirmed absent' },
  { value: 'unknown', label: 'Unknown' },
];
export const SAMPLE_PHENOTYPES = [
  { hpo_id: 'HP:0001250', name: 'Seizure', status: 'confirmed_present' },
  { hpo_id: 'HP:0001252', name: 'Hypotonia', status: 'confirmed_present' },
  { hpo_id: 'HP:0001263', name: 'Global developmental delay', status: 'suspected_present' },
];
export const LIMITS = { maxObservations: 20, maxResults: 20, defaultCandidates: 40 };
