#!/bin/bash

set -eu

if ! command -v mutt >/dev/null 2>&1; then
    echo "ERROR: mutt is required to send Smith CI failure notifications." >&2
    exit 1
fi

if [[ -z "${SMITH_CI_FAILURE_EMAIL_RECIPIENTS:-}" ]]; then
    echo "ERROR: SMITH_CI_FAILURE_EMAIL_RECIPIENTS is not set." >&2
    exit 1
fi

subject="Smith CI failed: ${SMITH_CI_WORKFLOW_TYPE:-unknown} ${CI_COMMIT_REF_NAME:-unknown}"

body=$(cat <<EOF
Smith CI pipeline failed.

Project: ${CI_PROJECT_PATH:-unknown}
Workflow: ${SMITH_CI_WORKFLOW_TYPE:-unknown}
Pipeline: ${CI_PIPELINE_URL:-unknown}
Branch: ${CI_COMMIT_REF_NAME:-unknown}
Commit: ${CI_COMMIT_SHA:-unknown}
Triggered by: ${GITLAB_USER_NAME:-unknown}
Runner: ${CI_RUNNER_DESCRIPTION:-unknown}
EOF
)

echo "${body}" | mutt -s "${subject}" -- ${SMITH_CI_FAILURE_EMAIL_RECIPIENTS}
