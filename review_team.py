"""Offline, deterministic review of self-reported evidence. No external tools or model calls."""
from collections import Counter, defaultdict
from typing import NamedTuple


class Check(NamedTuple):
    key: str
    name: str
    evidence: str
    question: str
    remediation: str


class Area(NamedTuple):
    key: str
    name: str
    description: str
    checks: tuple[Check, ...]


_AREAS = (
    Area("backups", "Backups", "Check that critical data can be recovered on time.", (
        Check("inventory", "Backup inventory", "the backup inventory",
              "Does the backup inventory cover every critical service?",
              "Add missing services to the inventory and assign a backup owner to each."),
        Check("schedule", "Backup schedule", "the latest backup job summary",
              "Did the latest scheduled backups finish within their expected windows?",
              "Assign missed jobs to the backup owner and record the next successful completion."),
        Check("retention", "Backup retention", "the retention schedule and approval",
              "Do retained copies meet the approved recovery window for each service?",
              "Align retention periods with approved recovery windows and document the change."),
        Check("exceptions", "Backup exceptions", "the backup exception register",
              "Have recurring backup failures been resolved or assigned a corrective plan?",
              "Record each recurring failure with an owner and a date for verification."),
        Check("restore", "Recovery test", "the latest restore exercise report",
              "Did the latest restore exercise recover usable data within the agreed time?",
              "Address the restore gaps and repeat the exercise with the service owner."),
    )),
    Area("access", "Access reviews", "Confirm that permissions match current responsibilities.", (
        Check("owners", "Access ownership", "the service owner register",
              "Does each service have a named reviewer for its access list?",
              "Assign a reviewer to each unowned service and schedule its review."),
        Check("changes", "Role changes", "the recent role change review",
              "Were recent transfers and departures included in the access review?",
              "Reconcile recent personnel changes with the review record."),
        Check("approval", "Access approvals", "the access approval record",
              "Has the service owner approved the current allocation of sensitive roles?",
              "Ask the service owner to review and resolve unapproved role assignments."),
        Check("temporary", "Temporary access", "the temporary access register",
              "Does each temporary permission have an owner and a current end date?",
              "Review expired or open-ended permissions with their owners and document each decision."),
        Check("closure", "Access follow-up", "the closure record for access findings",
              "Has a second reviewer verified the closure of overdue access findings?",
              "Assign an independent reviewer to verify and record each overdue correction."),
    )),
    Area("logging", "Logging coverage", "Review evidence that operational records are complete and usable.", (
        Check("scope", "Logging inventory", "the logging coverage inventory",
              "Does the logging inventory include all critical services?",
              "Reconcile the inventory with the critical service list and assign owners to gaps."),
        Check("freshness", "Record freshness", "the latest log delivery summary",
              "Does the latest delivery summary show current records for every expected service?",
              "Have service owners investigate missing deliveries and confirm the next reporting period."),
        Check("quality", "Record quality", "the record quality sample",
              "Can reviewers identify the source, time and outcome of each sampled event?",
              "Agree on required fields and repeat the quality sample after correcting omissions."),
        Check("retention", "Log retention", "the log retention review",
              "Do the available records cover the approved retention period?",
              "Resolve gaps with the records owner and document any period that cannot be recovered."),
        Check("review", "Log review cycle", "the signed operational review",
              "Was the latest operational review completed with follow-up owners for open items?",
              "Complete the outstanding review and assign each open item to a named owner."),
    )),
    Area("data", "Data protection", "Trace how sensitive information is owned, shared and retired.", (
        Check("inventory", "Data inventory", "the data inventory with ownership details",
              "Does every sensitive dataset have a named owner and an assigned classification?",
              "Ask the data steward to fill ownership and classification gaps."),
        Check("purpose", "Collection purpose", "the documented collection purposes",
              "Does each collected field have a documented business purpose?",
              "Review fields without a clear purpose and remove unnecessary collection."),
        Check("sharing", "Sharing review", "the approved sharing register",
              "Are current recipients and purposes covered by an approved sharing agreement?",
              "Reconcile active sharing with approvals and resolve unsupported uses."),
        Check("disposal", "Disposal review", "the latest data disposal record",
              "Were records due for disposal handled according to the retention schedule?",
              "Have the records owner resolve overdue disposal or document approved holds."),
        Check("exceptions", "Privacy exceptions", "the privacy exception decisions",
              "Have all outstanding privacy exceptions been reviewed by the accountable owner?",
              "Arrange a privacy review and record a decision and review date for each exception."),
    )),
    Area("incident", "Incident readiness", "Check that people know their response roles and next steps.", (
        Check("contacts", "Contact roster", "the verified response contact roster",
              "Were primary and backup response contacts confirmed during the current review cycle?",
              "Confirm availability and replace outdated contacts in the response roster."),
        Check("roles", "Response roles", "the incident role assignments",
              "Do responders have documented duties and handoff responsibilities?",
              "Assign missing duties and agree on handoffs with the response team."),
        Check("guidance", "Response guidance", "the approved response procedures",
              "Do response procedures reflect the services and teams currently in use?",
              "Revise outdated procedures and obtain sign-off from the affected teams."),
        Check("communications", "Communication plan", "the incident communication plan",
              "Does the plan name who approves updates for each audience?",
              "Name an approver and a backup for each audience and circulate the plan."),
        Check("exercise", "Exercise follow-up", "the exercise report and action log",
              "Did the most recent exercise produce tracked actions for the gaps it identified?",
              "Run a response exercise and assign an owner and due date to each unresolved gap."),
    )),
    Area("release", "Release quality", "Check that release decisions use reliable tests and independent review.", (
        Check("criteria", "Acceptance criteria", "the approved acceptance criteria",
              "Do the release criteria describe the intended behavior of the change?",
              "Agree on expected behavior with the product owner before judging test results."),
        Check("results", "Test record", "the test report for the proposed release",
              "Do the test results correspond to the exact build proposed for release?",
              "Repeat the required tests on the proposed build and attach its identifier."),
        Check("conflicts", "Test consistency", "the record of test and specification reviews",
              "Were contradictions between tests and the specification resolved by a reviewer?",
              "Send conflicting expectations to an independent reviewer and record the agreed correction."),
        Check("peer", "Peer approval", "the independent code review record",
              "Did someone other than the author approve the change after reviewing outstanding comments?",
              "Assign an independent reviewer and close outstanding comments before approval."),
        Check("rollback", "Release recovery", "the release recovery rehearsal",
              "Has the team demonstrated a workable recovery plan for this release?",
              "Rehearse the recovery plan and document the outcome before release."),
    )),
    Area("vendors", "Vendor reviews", "Check that suppliers have current oversight and clear obligations.", (
        Check("ownership", "Vendor ownership", "the supplier register",
              "Does every active supplier have an internal owner?",
              "Reconcile active suppliers with the register and assign an owner to each gap."),
        Check("scope", "Vendor scope", "the supplier service descriptions",
              "Are the services and data handled by each supplier documented?",
              "Update each incomplete service description with its owner and data scope."),
        Check("agreements", "Vendor obligations", "the active supplier agreements",
              "Do active agreements cover the service and data handling duties under review?",
              "Ask the contract owner to resolve uncovered responsibilities."),
        Check("assurance", "Vendor assurance", "the latest supplier review reports",
              "Have critical suppliers completed their scheduled assurance reviews?",
              "Schedule outstanding reviews and record any gaps in the supplier register."),
        Check("renewal", "Renewal decision", "the documented supplier renewal decisions",
              "Have outstanding supplier findings been considered in renewal decisions?",
              "Have the accountable owner assess open findings before approving renewal."),
    )),
    Area("continuity", "Business continuity", "Assess how essential work continues during service interruptions.", (
        Check("priorities", "Service priorities", "the prioritized service catalog",
              "Has the business identified which services must resume first?",
              "Agree on service priorities and record them in the continuity plan."),
        Check("dependencies", "Service dependencies", "the dependency register",
              "Does the plan identify the people and suppliers each essential service depends on?",
              "Review each service with its owner and document missing dependencies."),
        Check("objectives", "Recovery objectives", "the business recovery objectives",
              "Has the business owner approved a maximum interruption period for each essential service?",
              "Obtain business approval for recovery objectives and record any capacity gaps."),
        Check("fallback", "Fallback procedures", "the fallback procedures and staffing plan",
              "Can assigned staff continue essential work during a primary service interruption?",
              "Document alternate procedures and train the staff responsible for using them."),
        Check("exercise", "Continuity rehearsal", "the continuity rehearsal results",
              "Did the latest continuity rehearsal meet the approved business objectives?",
              "Resolve the missed objectives and schedule another rehearsal with affected teams."),
    )),
)

_LEVELS = ("Operator", "Operator", "Associate analyst", "Associate analyst", "Senior analyst")
_LEADS = ("3", "4", "5", "5", "lead")
_STATES = ("pass", "fail", "unknown")
_EXAMPLE = {
    "backups-restore": "fail", "access-temporary": "unknown", "logging-quality": "unknown",
    "incident-contacts": "fail", "incident-exercise": "unknown", "release-conflicts": "fail",
    "vendors-assurance": "unknown", "continuity-dependencies": "unknown",
}


def roster():
    """Return fresh, JSON-compatible objects so callers cannot mutate the review rules."""
    areas, agents, checks, sample = [], [], [], {}
    for area in _AREAS:
        areas.append(dict(id=area.key, name=area.name, description=area.description))
        for i, check in enumerate(area.checks):
            agent = f"{area.key}-{i + 1}"
            check_id = f"{area.key}-{check.key}"
            agents.append(dict(id=agent, name=check.name, level=_LEVELS[i], area=area.key,
                               task=f"Review {check.evidence}.", lead=f"{area.key}-{_LEADS[i]}"))
            checks.append(dict(id=check_id, agent=agent, area=area.key, question=check.question,
                               remediation=check.remediation))
            sample[check_id] = _EXAMPLE.get(check_id, "pass")
        agents.append(dict(id=f"{area.key}-lead", name=f"{area.name} lead", level="Area lead",
                           area=area.key, task=area.description, lead="coordinator"))
    agents.extend([
        dict(id="coordinator", name="Review coordinator", level="Coordinator", area="all",
             task="Combine area decisions and prioritize open findings.", lead="signoff"),
        dict(id="qa", name="Quality assurance", level="Independent QA", area="all",
             task="Recount responses and reconcile every finding with the submitted answers.", lead="signoff"),
        dict(id="signoff", name="Decision owner", level="Sign-off", area="all",
             task="Record the checklist decision after reconciliation.", lead=None),
    ])
    return dict(areas=areas, agents=agents, checks=checks, sample=sample)


def _decision(counts):
    if counts["fail"]:
        return "Action required"
    return "Needs evidence" if counts["unknown"] else "Ready"


def _reconcile(answers, counts, findings):
    """Independently check the totals and that every open check appears once."""
    actual = Counter(answers.values())
    expected = {(key, value) for key, value in answers.items() if value != "pass"}
    reported = {(item["check"], item["status"]) for item in findings}
    if (any(actual[s] != counts[s] for s in _STATES) or len(findings) != len(expected)
            or reported != expected):
        raise RuntimeError("The review totals or findings did not reconcile. Sign-off withheld.")


def review(answers: dict):
    """Only fixed checklist IDs and three response values enter the review."""
    if not isinstance(answers, dict):
        raise ValueError("Submit a mapping of check IDs to responses.")
    team = roster()
    known = {c["id"] for c in team["checks"]}
    if not answers.keys() <= known:
        raise ValueError("Unknown check ID. Use the current review checklist.")
    if any(type(v) is not str or v not in _STATES for v in answers.values()):
        raise ValueError("Each response must be pass, fail or unknown.")
    complete = {key: answers.get(key, "unknown") for key in known}
    agents = {a["id"]: a for a in team["agents"]}
    activity, areas, findings = [], [], []
    handoffs = defaultdict(list)

    def report(agent, message):
        activity.append(dict(agent=agent, message=message))

    # Route each branch's own evidence and inherited evidence to its next reviewer.
    for area in _AREAS:
        for i, check in enumerate(area.checks, 1):
            agent = agents[f"{area.key}-{i}"]
            key = f"{area.key}-{check.key}"
            status = complete[key]
            if status != "pass":
                action = check.remediation if status == "fail" else f"Request {check.evidence} from the area owner."
                findings.append(dict(check=key, status=status, action=action))
            branch = handoffs[agent["id"]]
            branch.append(status)
            handoffs[agent["lead"]].extend(branch)
            recipient = agents[agent["lead"]]["name"]
            amount = "1 check" if len(branch) == 1 else f"{len(branch)} checks"
            report(agent["id"], f"Recorded {status}. Sent {amount} to {recipient}.")
        lead = f"{area.key}-lead"
        totals = {s: handoffs[lead].count(s) for s in _STATES}
        decision = _decision(totals)
        areas.append(dict(id=area.key, decision=decision, **totals))
        report(lead, f"{decision}. Sent the area summary to the coordinator.")

    counts = {s: sum(area[s] for area in areas) for s in _STATES}
    findings.sort(key=lambda item: item["status"] != "fail")
    report("coordinator", f"Combined {len(areas)} area reports and sent {len(findings)} open findings to QA.")
    _reconcile(complete, counts, findings)
    report("qa", f"Reconciled all {len(complete)} responses and the findings list. Sent totals for sign-off.")
    decision = _decision(counts)
    report("signoff", f"{decision}. This result reflects self-reported evidence only.")
    return dict(counts=counts, decision=decision, areas=areas, activity=activity, findings=findings)
