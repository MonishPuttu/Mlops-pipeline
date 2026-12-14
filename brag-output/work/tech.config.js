window.CFG = {
 "name": "Pharma MLOps Pipeline",
 "accent": "#3FB950",
 "accent2": "#4E79A7",
 "arch": {
  "cols": [
   [
    {
     "t": "Ingest + validate",
     "s": "15 data checks"
    },
    {
     "t": "Feature engineering",
     "s": "DVC lineage"
    }
   ],
   [
    {
     "t": "Train 3 models",
     "s": "tracked in MLflow"
    },
    {
     "t": "IQ / OQ / PQ gates",
     "s": "GxP-style validation"
    }
   ],
   [
    {
     "t": "Model registry",
     "s": "versioned"
    },
    {
     "t": "FastAPI serving",
     "s": "Prometheus metrics"
    }
   ],
   [
    {
     "t": "KS-test drift monitor",
     "s": "Evidently · alerts"
    },
    {
     "t": "Auto-retrain",
     "s": "Airflow DAG"
    }
   ]
  ],
  "edges": [
   [
    "Ingest + validate",
    "Feature engineering"
   ],
   [
    "Feature engineering",
    "Train 3 models"
   ],
   [
    "Train 3 models",
    "IQ / OQ / PQ gates"
   ],
   [
    "IQ / OQ / PQ gates",
    "Model registry"
   ],
   [
    "Model registry",
    "FastAPI serving"
   ],
   [
    "FastAPI serving",
    "KS-test drift monitor"
   ],
   [
    "KS-test drift monitor",
    "Auto-retrain"
   ]
  ]
 },
 "decisions": [
  {
   "t": "Validate before you train",
   "b": "Fifteen data checks gate the pipeline, so bad batches never reach a model."
  },
  {
   "t": "Governance as a pipeline stage",
   "b": "Pharma-style IQ/OQ/PQ qualification is automated before any model is registered."
  },
  {
   "t": "Close the loop",
   "b": "KS-test drift monitoring triggers retraining, re-qualification and promotion of a new version."
  }
 ],
 "stack": [
  "Python",
  "scikit-learn",
  "MLflow",
  "DVC",
  "FastAPI",
  "Airflow",
  "Prometheus",
  "Grafana",
  "Kubernetes"
 ],
 "metrics": [
  {
   "v": 0.9863,
   "dec": 4,
   "l": "F1 · random forest"
  },
  {
   "v": 0.9949,
   "dec": 4,
   "l": "ROC-AUC"
  },
  {
   "v": 25,
   "suf": "%",
   "l": "features drifted → retrain"
  },
  {
   "v": 24,
   "suf": "s",
   "l": "to retrain + promote v2"
  }
 ],
 "note": "Metrics from a real local run of the pipeline on its synthetic dataset.",
 "skills": [
  "MLOps",
  "Model governance",
  "Observability",
  "Python ML engineering"
 ],
 "person": {
  "name": "Monish Puttu",
  "role": "Software engineer · full-stack, AI & ML systems",
  "links": [
   "github.com/monishputtu",
   "monishputtu.com"
  ],
  "status": "Open to opportunities"
 }
};
