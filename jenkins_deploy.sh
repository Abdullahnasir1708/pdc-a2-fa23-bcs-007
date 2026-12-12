
#!/usr/bin/env bash
set -Eeuo pipefail

# =========================================================
# FOOD101 - PDC ASSIGNMENT 2
# Jenkins -> Kaggle GPU Retraining -> Accuracy Check
# -> Docker Build -> Validation -> Deployment
# =========================================================

# -------------------------
# PROJECT CONFIGURATION
# -------------------------

PROJECT_DIR="${WORKSPACE:-$(pwd)}"
KAGGLE_DIR="$PROJECT_DIR/kaggle"
DATA_DIR="$PROJECT_DIR/data"
STAGING_DIR="$PROJECT_DIR/.jenkins_staging"
OUTPUT_DIR="$STAGING_DIR/kaggle_output"

STUDENT_ID="FA23-BCS-007"

KAGGLE_KERNEL="abdullahnasirrrrr/pdc-a2-fa23-bcs-007-food101"
KAGGLE_BATCH_DATASET="abdullahnasirrrrr/food101-retrain-batches"
KAGGLE_CHECKPOINT_DATASET="abdullahnasirrrrr/food101-current-model"

DOCKER_IMAGE="abdullahansari627/fa23-bcs-007-food101"

AWS_API_URL="http://127.0.0.1:5000"
CONTAINER_NAME="food101-api"

MAX_WAIT_SECONDS=2400
POLL_INTERVAL=30

DOCKER="${DOCKER:-docker}"

# -------------------------
# LOGGING
# -------------------------

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

fail() {
    log "ERROR: $*"
    exit 1
}

cleanup() {
    if [[ -n "${CANDIDATE_CONTAINER:-}" ]]; then
        $DOCKER rm -f "$CANDIDATE_CONTAINER" >/dev/null 2>&1 || true
    fi
}

trap cleanup EXIT

# -------------------------
# VALIDATE ENVIRONMENT
# -------------------------

log "Starting Food101 deployment pipeline"

cd "$PROJECT_DIR"

command -v python3 >/dev/null || fail "Python 3 is missing"
command -v curl >/dev/null || fail "curl is missing"
command -v git >/dev/null || fail "Git is missing"
command -v kaggle >/dev/null || fail "Kaggle CLI is missing"
command -v "$DOCKER" >/dev/null || fail "Docker is missing"

[[ -n "${KAGGLE_API_TOKEN:-}" ]] || fail "KAGGLE_API_TOKEN is not configured"
[[ -n "${DOCKERHUB_USERNAME:-}" ]] || fail "DOCKERHUB_USERNAME is not configured"
[[ -n "${DOCKERHUB_TOKEN:-}" ]] || fail "DOCKERHUB_TOKEN is not configured"

[[ -f "$KAGGLE_DIR/train.py" ]] || fail "kaggle/train.py is missing"
[[ -f "$KAGGLE_DIR/kernel-metadata.json" ]] || fail "Kaggle kernel metadata is missing"
[[ -f "$PROJECT_DIR/Dockerfile" ]] || fail "Dockerfile is missing"
[[ -d "$PROJECT_DIR/app" ]] || fail "app directory is missing"
[[ -d "$DATA_DIR" ]] || fail "data directory is missing"

mkdir -p "$STAGING_DIR" "$OUTPUT_DIR"

# Kaggle CLI supports the API token through this environment variable.
export KAGGLE_API_TOKEN

# -------------------------
# DETECT NEW DATA BATCH
# -------------------------

log "Checking Git changes in data/"

if ! git rev-parse HEAD~1 >/dev/null 2>&1; then
    fail "Cannot identify previous commit. A previous commit is required."
fi

mapfile -t CHANGED_FILES < <(
    git diff --name-only HEAD~1 HEAD -- data/
)

CSV_FILE=""

for file in "${CHANGED_FILES[@]}"; do
    if [[ "$file" == *.csv && -f "$PROJECT_DIR/$file" ]]; then
        CSV_FILE="$PROJECT_DIR/$file"
        break
    fi
done

if [[ -z "$CSV_FILE" ]]; then
    log "No new CSV batch detected."
    log "Nothing to retrain."
    exit 0
fi

BATCH_ID="$(basename "$CSV_FILE" .csv)"

log "Detected batch: $BATCH_ID"

# -------------------------
# VALIDATE BATCH CSV
# -------------------------

python3 - "$CSV_FILE" <<'PY'
import csv
import sys

path = sys.argv[1]

with open(path, newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    fields = set(reader.fieldnames or [])

    if not {"image_id", "label"}.issubset(fields):
        raise SystemExit(
            "ERROR: CSV must contain image_id and label columns."
        )

    rows = list(reader)

if not rows:
    raise SystemExit("ERROR: Batch CSV is empty.")

if len(rows) > 1000:
    raise SystemExit("ERROR: Batch contains more than 1000 rows.")

for row in rows:
    if not row.get("image_id") or not row.get("label"):
        raise SystemExit("ERROR: Empty image_id or label found.")

print("CSV validation successful.")
print("Batch images:", len(rows))
PY

# -------------------------
# PREPARE BATCH DATASET
# -------------------------

log "Preparing Kaggle batch dataset"

BATCH_DIR="$STAGING_DIR/batch-dataset"

rm -rf "$BATCH_DIR"
mkdir -p "$BATCH_DIR"

# Include the complete data directory so image files
# committed alongside the CSV are included.
cp -R "$DATA_DIR/." "$BATCH_DIR/"

cp "$PROJECT_DIR/kaggle/dataset-metadata.template.json" \
   "$BATCH_DIR/dataset-metadata.json"

python3 - "$BATCH_DIR/dataset-metadata.json" "$KAGGLE_BATCH_DATASET" <<'PY'
import json
import sys

path, dataset_id = sys.argv[1:3]

with open(path) as f:
    metadata = json.load(f)

metadata["id"] = dataset_id

with open(path, "w") as f:
    json.dump(metadata, f, indent=2)
PY

# Create the dataset if it does not exist.
# Otherwise publish a new version.
if kaggle datasets status "$KAGGLE_BATCH_DATASET" >/dev/null 2>&1; then
    log "Batch dataset exists. Publishing new version."

    kaggle datasets version \
        -p "$BATCH_DIR" \
        -m "Jenkins batch $BATCH_ID"
else
    log "Creating batch dataset."

    kaggle datasets create \
        -p "$BATCH_DIR" \
        -r zip
fi

# -------------------------
# PREPARE CHECKPOINT DATASET
# -------------------------

log "Preparing current model checkpoint dataset"

CHECKPOINT_DIR="$STAGING_DIR/checkpoint-dataset"

rm -rf "$CHECKPOINT_DIR"
mkdir -p "$CHECKPOINT_DIR"

[[ -s "$PROJECT_DIR/model.pt" ]] || fail "Current model.pt is missing"
[[ -s "$PROJECT_DIR/metrics.json" ]] || fail "Current metrics.json is missing"

cp "$PROJECT_DIR/model.pt" "$CHECKPOINT_DIR/model.pt"
cp "$PROJECT_DIR/metrics.json" "$CHECKPOINT_DIR/metrics.json"

cat > "$CHECKPOINT_DIR/dataset-metadata.json" <<EOF
{
  "id": "$KAGGLE_CHECKPOINT_DATASET",
  "title": "Food101 Current Model Checkpoint",
  "licenses": [
    {
      "name": "CC0-1.0"
    }
  ]
}
EOF

if kaggle datasets status "$KAGGLE_CHECKPOINT_DATASET" >/dev/null 2>&1; then
    log "Updating checkpoint dataset."

    kaggle datasets version \
        -p "$CHECKPOINT_DIR" \
        -m "Checkpoint before $BATCH_ID"
else
    log "Creating checkpoint dataset."

    kaggle datasets create \
        -p "$CHECKPOINT_DIR" \
        -r zip
fi

# -------------------------
# UPDATE KAGGLE KERNEL INPUTS
# -------------------------

log "Updating Kaggle kernel metadata"

cp "$KAGGLE_DIR/kernel-metadata.json" \
   "$STAGING_DIR/kernel-metadata.backup.json"

python3 - \
    "$KAGGLE_DIR/kernel-metadata.json" \
    "$KAGGLE_BATCH_DATASET" \
    "$KAGGLE_CHECKPOINT_DATASET" <<'PY'
import json
import sys

path, batch_dataset, checkpoint_dataset = sys.argv[1:4]

with open(path) as f:
    metadata = json.load(f)

sources = metadata.get("dataset_sources", [])

required = [
    "dansbecker/food-101",
    batch_dataset,
    checkpoint_dataset
]

for source in required:
    if source not in sources:
        sources.append(source)

metadata["dataset_sources"] = sources
metadata["enable_gpu"] = "true"
metadata["enable_internet"] = "true"
metadata["machine_shape"] = "NvidiaTeslaT4x2"

with open(path, "w") as f:
    json.dump(metadata, f, indent=2)

print("Kaggle metadata updated.")
PY

# -------------------------
# PUSH KAGGLE KERNEL
# -------------------------

log "Submitting Kaggle GPU retraining job"

kaggle kernels push -p "$KAGGLE_DIR"

# -------------------------
# WAIT FOR KAGGLE COMPLETION
# -------------------------

log "Waiting for Kaggle training"

ELAPSED=0
KAGGLE_COMPLETE=0

while (( ELAPSED < MAX_WAIT_SECONDS )); do

    STATUS="$(kaggle kernels status "$KAGGLE_KERNEL" 2>&1 || true)"

    log "Kaggle status: $STATUS"

    if grep -qi "COMPLETE" <<< "$STATUS"; then
        KAGGLE_COMPLETE=1
        break
    fi

    if grep -Eqi "ERROR|FAILED|CANCELLED" <<< "$STATUS"; then
        fail "Kaggle training failed: $STATUS"
    fi

    sleep "$POLL_INTERVAL"
    ELAPSED=$((ELAPSED + POLL_INTERVAL))
done

if (( KAGGLE_COMPLETE == 0 )); then
    fail "Kaggle training timed out after 40 minutes."
fi

# -------------------------
# DOWNLOAD TRAINED OUTPUTS
# -------------------------

log "Downloading trained model and metrics"

rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

kaggle kernels output \
    "$KAGGLE_KERNEL" \
    -p "$OUTPUT_DIR" \
    --force

[[ -s "$OUTPUT_DIR/model.pt" ]] || fail "Kaggle output model.pt missing"
[[ -s "$OUTPUT_DIR/metrics.json" ]] || fail "Kaggle output metrics.json missing"

# -------------------------
# READ NEW METRICS
# -------------------------

NEW_ACCURACY="$(
python3 - "$OUTPUT_DIR/metrics.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    metrics = json.load(f)

accuracy = float(metrics["accuracy"])

if not 0 <= accuracy <= 1:
    raise SystemExit("Invalid accuracy value.")

if metrics.get("student_id") != "FA23-BCS-007":
    raise SystemExit("Student ID mismatch in metrics.")

print(accuracy)
PY
)"

VERSION_TAG="$(
python3 - "$OUTPUT_DIR/metrics.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    print(json.load(f)["model_version"])
PY
)"

log "New model accuracy: $NEW_ACCURACY"
log "New model version: $VERSION_TAG"

# -------------------------
# GET CURRENT DEPLOYED ACCURACY
# -------------------------

log "Checking currently deployed model accuracy"

CURRENT_ACCURACY="$(
curl -fsS --max-time 10 "$AWS_API_URL/accuracy" 2>/dev/null |
python3 -c '
import json, sys
try:
    print(float(json.load(sys.stdin)["accuracy"]))
except Exception:
    print("0")
' || echo "0"
)"

log "Current deployed accuracy: $CURRENT_ACCURACY"

# -------------------------
# COMPARE ACCURACY
# -------------------------

python3 - "$NEW_ACCURACY" "$CURRENT_ACCURACY" <<'PY'
import sys

new = float(sys.argv[1])
old = float(sys.argv[2])

if new <= old:
    print("MODEL_REJECTED")
    sys.exit(2)

print("MODEL_ACCEPTED")
PY

COMPARE_RESULT=$?

if [[ "$COMPARE_RESULT" -eq 2 ]]; then
    log "MODEL REJECTED: New accuracy is not better."
    log "Existing deployment will remain unchanged."
    exit 0
elif [[ "$COMPARE_RESULT" -ne 0 ]]; then
    fail "Accuracy comparison failed."
fi

log "New model has better accuracy. Preparing deployment."

# -------------------------
# CREATE ISOLATED DOCKER BUILD
# -------------------------

log "Creating isolated Docker build context"

DEPLOY_CONTEXT="$STAGING_DIR/deploy-context"

rm -rf "$DEPLOY_CONTEXT"
mkdir -p "$DEPLOY_CONTEXT"

cp "$PROJECT_DIR/Dockerfile" "$DEPLOY_CONTEXT/Dockerfile"
cp -R "$PROJECT_DIR/app" "$DEPLOY_CONTEXT/app"

# These are the newly trained files, not the old Git files.
cp "$OUTPUT_DIR/model.pt" "$DEPLOY_CONTEXT/model.pt"
cp "$OUTPUT_DIR/metrics.json" "$DEPLOY_CONTEXT/metrics.json"

[[ -s "$DEPLOY_CONTEXT/model.pt" ]] || fail "New model missing from build context"
[[ -s "$DEPLOY_CONTEXT/metrics.json" ]] || fail "New metrics missing from build context"

CANDIDATE_TAG="candidate-${BUILD_NUMBER:-manual}"
CANDIDATE_IMAGE="$DOCKER_IMAGE:$CANDIDATE_TAG"

log "Building candidate Docker image"

$DOCKER build \
    -t "$CANDIDATE_IMAGE" \
    "$DEPLOY_CONTEXT"

# -------------------------
# TEST CANDIDATE CONTAINER
# -------------------------

CANDIDATE_CONTAINER="food101-candidate-${BUILD_NUMBER:-manual}"

log "Starting candidate container"

$DOCKER run -d \
    --name "$CANDIDATE_CONTAINER" \
    -p 5001:5000 \
    "$CANDIDATE_IMAGE"

log "Testing candidate API"

HEALTHY=0

for attempt in {1..30}; do
    if curl -fsS --max-time 5 \
        http://127.0.0.1:5001/accuracy \
        >/dev/null 2>&1; then
        HEALTHY=1
        break
    fi

    sleep 2
done

if (( HEALTHY == 0 )); then
    $DOCKER logs "$CANDIDATE_CONTAINER" || true
    fail "Candidate API did not become healthy."
fi

CANDIDATE_ACCURACY="$(
curl -fsS http://127.0.0.1:5001/accuracy |
python3 -c 'import json,sys; print(float(json.load(sys.stdin)["accuracy"]))'
)"

log "Candidate API accuracy: $CANDIDATE_ACCURACY"

python3 - "$NEW_ACCURACY" "$CANDIDATE_ACCURACY" <<'PY'
import sys

expected = float(sys.argv[1])
actual = float(sys.argv[2])

if abs(expected - actual) > 0.000001:
    raise SystemExit(
        "Candidate API metrics do not match the Kaggle output."
    )
PY

# -------------------------
# DOCKER HUB LOGIN
# -------------------------

log "Logging in to Docker Hub"

printf '%s' "$DOCKERHUB_TOKEN" |
    $DOCKER login \
        --username "$DOCKERHUB_USERNAME" \
        --password-stdin

# -------------------------
# TAG AND PUSH
# -------------------------

log "Tagging validated candidate image"

$DOCKER tag "$CANDIDATE_IMAGE" "$DOCKER_IMAGE:$VERSION_TAG"
$DOCKER tag "$CANDIDATE_IMAGE" "$DOCKER_IMAGE:latest"

# Push only after candidate validation.
log "Pushing versioned image"

$DOCKER push "$DOCKER_IMAGE:$VERSION_TAG"

log "Pushing latest image"

$DOCKER push "$DOCKER_IMAGE:latest"

# -------------------------
# DEPLOY WITH ROLLBACK
# -------------------------

log "Deploying validated model"

BACKUP_CONTAINER="${CONTAINER_NAME}-backup"

$DOCKER rm -f "$BACKUP_CONTAINER" >/dev/null 2>&1 || true

HAD_OLD_CONTAINER=0

if $DOCKER container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    HAD_OLD_CONTAINER=1

    $DOCKER stop "$CONTAINER_NAME"
    $DOCKER rename "$CONTAINER_NAME" "$BACKUP_CONTAINER"
fi

if $DOCKER container inspect "$CANDIDATE_CONTAINER" >/dev/null 2>&1; then
    $DOCKER stop "$CANDIDATE_CONTAINER" >/dev/null 2>&1 || true
    $DOCKER rm "$CANDIDATE_CONTAINER" >/dev/null 2>&1 || true
fi

if ! $DOCKER run -d \
    --name "$CONTAINER_NAME" \
    --restart unless-stopped \
    -p 5000:5000 \
    "$DOCKER_IMAGE:$VERSION_TAG"; then

    log "Deployment failed. Restoring previous container."

    if (( HAD_OLD_CONTAINER == 1 )); then
        $DOCKER rename "$BACKUP_CONTAINER" "$CONTAINER_NAME"
        $DOCKER start "$CONTAINER_NAME"
    fi

    fail "New container could not start."
fi

# -------------------------
# VERIFY PRODUCTION API
# -------------------------

log "Verifying production API"

DEPLOYED=0

for attempt in {1..30}; do
    if curl -fsS --max-time 5 \
        "$AWS_API_URL/accuracy" \
        >/dev/null 2>&1; then
        DEPLOYED=1
        break
    fi

    sleep 2
done

if (( DEPLOYED == 0 )); then

    log "Production health check failed."

    $DOCKER rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

    if (( HAD_OLD_CONTAINER == 1 )); then
        $DOCKER rename "$BACKUP_CONTAINER" "$CONTAINER_NAME"
        $DOCKER start "$CONTAINER_NAME"
    fi

    fail "Deployment rolled back."
fi

# -------------------------
# CLEANUP
# -------------------------

if (( HAD_OLD_CONTAINER == 1 )); then
    $DOCKER rm -f "$BACKUP_CONTAINER" >/dev/null 2>&1 || true
fi

log "================================================="
log "FOOD101 DEPLOYMENT SUCCESSFUL"
log "Student ID: $STUDENT_ID"
log "Batch: $BATCH_ID"
log "Model version: $VERSION_TAG"
log "Accuracy: $NEW_ACCURACY"
log "Docker image: $DOCKER_IMAGE:$VERSION_TAG"
log "================================================="
