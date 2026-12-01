# Google Cloud Run deployment

The existing root `Dockerfile` is used unchanged as the application image:
Next.js on port 7860 proxies to FastAPI, which serves the DenseNet model and
Grad-CAM, and the same container starts PostGIS. Ollama is optional; the report
endpoint falls back to a deterministic grounded template.

The GitHub Actions workflow at `.github/workflows/deploy-cloud-run.yml` builds
and pushes on `master` or `main` when application or container files change,
deploys the image, then checks `/health`, clinics, outbreak clusters, image
upload, prediction, PNG heatmap, and report. It also deletes the temporary
Artifact Registry image after deployment. Cloud Run retains its serving copy
while the revision is active ([container image deployment docs](https://docs.cloud.google.com/run/docs/deploying)).

## One-time Google Cloud setup

Use a Google Cloud project with billing enabled. Choose `us-central1` to match
the region used for the published Cloud Run free-tier figures; you can select
another supported region, with different rates and latency. The setup enables
Cloud Run, Artifact Registry, IAM Credentials, and Security Token Service.

Run these commands from an authenticated `gcloud` terminal after replacing
`PROJECT_ID` with the project ID. They create a private image repository,
separate deployment and runtime service accounts, and a GitHub OIDC provider
restricted to this repository's `master` or `main` branch. No service-account key is
created or stored.

```bash
export PROJECT_ID="your-google-cloud-project-id"
export REGION="us-central1"
export REPOSITORY="pneumonia-demo"
export SERVICE="pneumonia-detector"
export DEPLOY_SA="github-cloud-run-deploy"
export RUNTIME_SA="pneumonia-cloud-run-runtime"
export POOL="github-actions"
export PROVIDER="pneumonia-detector"

gcloud config set project "$PROJECT_ID"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com

gcloud artifacts repositories create "$REPOSITORY" \
  --project "$PROJECT_ID" --location "$REGION" \
  --repository-format docker --description "Ephemeral Cloud Run demo images"

gcloud iam service-accounts create "$DEPLOY_SA" --project "$PROJECT_ID" \
  --display-name "GitHub Actions Cloud Run deployer"
gcloud iam service-accounts create "$RUNTIME_SA" --project "$PROJECT_ID" \
  --display-name "Pneumonia demo Cloud Run runtime"

export PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" \
  --format='value(projectNumber)')"
export DEPLOY_EMAIL="${DEPLOY_SA}@${PROJECT_ID}.iam.gserviceaccount.com"
export RUNTIME_EMAIL="${RUNTIME_SA}@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud iam workload-identity-pools create "$POOL" --project "$PROJECT_ID" \
  --location global --display-name "GitHub Actions"
gcloud iam workload-identity-pools providers create-oidc "$PROVIDER" \
  --project "$PROJECT_ID" --location global --workload-identity-pool "$POOL" \
  --display-name "Pneumonia detector GitHub repository" \
  --issuer-uri "https://token.actions.githubusercontent.com/" \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition "assertion.repository == 'Soumyaditya25/Explainable-pneumonia-detector' && (assertion.ref == 'refs/heads/master' || assertion.ref == 'refs/heads/main')"

gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member "serviceAccount:${DEPLOY_EMAIL}" --role roles/run.admin
gcloud artifacts repositories add-iam-policy-binding "$REPOSITORY" \
  --project "$PROJECT_ID" --location "$REGION" \
  --member "serviceAccount:${DEPLOY_EMAIL}" --role roles/artifactregistry.repoAdmin
gcloud iam service-accounts add-iam-policy-binding "$RUNTIME_EMAIL" \
  --project "$PROJECT_ID" --member "serviceAccount:${DEPLOY_EMAIL}" \
  --role roles/iam.serviceAccountUser
gcloud iam service-accounts add-iam-policy-binding "$DEPLOY_EMAIL" \
  --project "$PROJECT_ID" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/Soumyaditya25/Explainable-pneumonia-detector"

echo "WIF provider: projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"
echo "Deploy service account: ${DEPLOY_EMAIL}"
echo "Runtime service account: ${RUNTIME_EMAIL}"
```

## GitHub repository variables

In **Settings → Secrets and variables → Actions → Variables**, add these
repository variables (they are identifiers, not credentials):

| Variable | Value |
| --- | --- |
| `GCP_PROJECT_ID` | Your project ID |
| `GCP_REGION` | `us-central1` (or the region you created the repository in) |
| `GCP_ARTIFACT_REPOSITORY` | `pneumonia-demo` (or the name you chose) |
| `GCP_SERVICE_NAME` | `pneumonia-detector` (or your chosen name) |
| `GCP_WIF_PROVIDER` | Full provider resource printed above |
| `GCP_DEPLOY_SERVICE_ACCOUNT` | Deployer service-account email printed above |
| `GCP_RUNTIME_SERVICE_ACCOUNT` | Runtime service-account email printed above |

No GitHub secret is required. Authentication uses GitHub's short-lived OIDC
identity and Google Workload Identity Federation, rather than a stored JSON
key ([Google auth action guidance](https://github.com/google-github-actions/auth)).
After setting the variables, run **Actions → Deploy to Google Cloud Run → Run
workflow** on `master`, or push an application change. The workflow summary
shows the public URL only after its live flow checks pass.

## Resource and cost settings

- Cloud Run request-based billing (`--cpu-throttling`), **2 vCPU / 4 GiB**, concurrency **1**,
  request timeout **300 seconds**, minimum instances **0**, maximum instances
  **1**. It scales to zero when idle and bounds concurrent compute.
- Region default `us-central1`. The current published request-based free tier
  lists 180,000 vCPU-seconds, 360,000 GiB-seconds, and 2 million requests per
  month; at 2 vCPU / 4 GiB, the CPU and memory allowances each correspond to
  about 25 instance-hours before other project usage ([Cloud Run pricing](https://cloud.google.com/run/pricing)).
- The full image includes CPU PyTorch, PostGIS, Node, and application
  dependencies, so it is larger than Artifact Registry's free storage
  allowance. The workflow deletes the pushed image after Cloud Run accepts the
  revision. The deploy identity has repository-scoped Artifact Registry admin
  only for that cleanup. This relies on Cloud Run's serving copy and means
  rollback may require rebuilding the old commit.
- Enable a small billing budget alert in **Billing → Budgets & alerts** before
  deploying. Alerts notify; they do not cap spend. The public endpoint can be
  invoked by anyone, and a sustained request stream can exceed free allowances
  even with one instance. Set a billing alert and disable/delete the service if
  charges must be stopped.

Cloud Run's filesystem is ephemeral. PostGIS is included in the existing
container and its schema/demo seeds are created at startup; prediction rows
can be lost when the instance scales to zero. Durable case history would
require a separately billed managed database and is intentionally not added.

## What must be provided before deployment

1. A Google Cloud project with billing enabled and permission to enable APIs,
   create service accounts/WIF, and grant the listed IAM roles.
2. The seven GitHub repository variables in the table above.
3. A billing budget alert appropriate for the project.

No Google Cloud credentials or private keys should be pasted into chat or
committed to the repository.
