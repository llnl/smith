#!/usr/bin/env python3
##############################################################################
# Copyright (c) Lawrence Livermore National Security, LLC and
# other Smith Project Developers. See the top-level COPYRIGHT file for details.
#
# SPDX-License-Identifier: (BSD-3-Clause)
##############################################################################

import os
import smtplib
import sys
from email.message import EmailMessage


def env_or_unknown(name):
    return os.environ.get(name, "unknown")


def main():
    recipients = os.environ.get("SMITH_CI_FAILURE_EMAIL_RECIPIENTS", "").split()
    if not recipients:
        print("ERROR: SMITH_CI_FAILURE_EMAIL_RECIPIENTS is not set.", file=sys.stderr)
        return 1

    # Set email sender based on the owner of the Scheduled Pipelines
    # https://lc.llnl.gov/gitlab/smith/smith/-/pipeline_schedules
    sender = "chapman39@llnl.gov"
    smtp_server = "smtp.llnl.gov"

    subject = (
        f"Smith CI failed: {env_or_unknown('SMITH_CI_WORKFLOW_TYPE')} "
        f"{env_or_unknown('CI_COMMIT_REF_NAME')}"
    )

    body = f"""Smith CI pipeline failed.

Project: {env_or_unknown('CI_PROJECT_PATH')}
Workflow: {env_or_unknown('SMITH_CI_WORKFLOW_TYPE')}
Pipeline: {env_or_unknown('CI_PIPELINE_URL')}
Branch: {env_or_unknown('CI_COMMIT_REF_NAME')}
Commit: {env_or_unknown('CI_COMMIT_SHA')}
Triggered by: {env_or_unknown('GITLAB_USER_NAME')}
Runner: {env_or_unknown('CI_RUNNER_DESCRIPTION')}
"""

    msg = EmailMessage()
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = subject
    msg.set_content(body)

    with smtplib.SMTP(smtp_server) as server:
        failed_recipients = server.sendmail(sender, recipients, msg.as_string())

    if failed_recipients:
        print(
            f"ERROR: failed to send Smith CI failure notification to: {failed_recipients}",
            file=sys.stderr,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
