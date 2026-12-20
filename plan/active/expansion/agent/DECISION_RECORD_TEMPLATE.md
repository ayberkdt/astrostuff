# ADR <ID>: <Title>
Status proposed/accepted/rejected
Context: benchmark domain, physical assumptions, research goal, existing API
Alternatives: native reference, external oracle, optional backend, approximations
Decision: exact conventions, algorithms, units, memory budget, validation
Rationale: literature and measurable target
Consequences: limitations, compatibility, dependency/license, uncertainty
Failure modes: invalid input, stiff/ill-conditioned/degenerate, resource overrun
Verification: analytic/independent/external experiment and thresholds
Rollback: how to disable or revert without breaking working code

Location (v1.1): `plan/decisions/ADR-<NNNN>-<slug>.md` in the repository, numbered in order; the backlog task that needs
the decision links it in its report. ADRs already required by v1.1: shared numerics location (`core/numerical/`),
Gaia access route (IRSA vs ESA), HEALPix implementation, infrastructure-exemption cap, heavy-oracle CI workflow.
