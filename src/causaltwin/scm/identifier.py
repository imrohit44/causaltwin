"""Formal PAG Generalized Adjustment Criterion (GAC) intervention identifier."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from typing import Any, Collection, Literal

from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport, EndpointMark
from causaltwin.scm.models import PartialSCM

IdentificationStatus = Literal[
    "IDENTIFIED",
    "INSUFFICIENT_INFORMATION",
    "UNSUPPORTED",
]
RigourLevel = Literal["FORMAL", "UNSUPPORTED"]
EffectType = Literal["total", "direct"]


@dataclass(frozen=True)
class InterventionIdentificationResult:
    """Structured PAG-GAC result with a diagnostic for possible treatment-outcome paths."""

    treatment: str
    outcome: str
    effect_type: EffectType
    method: str
    status: IdentificationStatus
    adjustment_set: tuple[str, ...] | None
    assumptions: tuple[str, ...]
    reasoning: tuple[str, ...]
    model_id: str
    schema_version: str
    latent_confounding_represented: bool
    rigour: RigourLevel
    possibly_directed_path_exists: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, strictly JSON-safe dictionary representation."""
        return {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "effect_type": self.effect_type,
            "method": self.method,
            "status": self.status,
            "adjustment_set": (
                list(self.adjustment_set) if self.adjustment_set is not None else None
            ),
            "assumptions": list(self.assumptions),
            "reasoning": list(self.reasoning),
            "model_id": self.model_id,
            "schema_version": self.schema_version,
            "latent_confounding_represented": self.latent_confounding_represented,
            "rigour": self.rigour,
            "possibly_directed_path_exists": self.possibly_directed_path_exists,
        }


@dataclass(frozen=True)
class _PAGView:
    """Internal adjacency and endpoint lookup built from DiscoveryReport.edges."""

    variables: tuple[str, ...]
    adj: dict[str, set[str]]
    endpoints: dict[tuple[str, str], EndpointMark]
    has_undirected_edges: bool

    @classmethod
    def from_report(cls, report: DiscoveryReport) -> _PAGView:
        var_set = set(report.variables)
        adj: dict[str, set[str]] = {v: set() for v in report.variables}
        endpoints: dict[tuple[str, str], EndpointMark] = {}
        has_undirected = False

        for edge in report.edges:
            u, v = edge.source, edge.target
            if u not in var_set or v not in var_set:
                raise ValueError(
                    f"Edge {edge.notation!r} references variable outside report.variables."
                )
            if u == v:
                raise ValueError(f"Self-loop detected on {u!r}.")
            if (u, v) in endpoints:
                raise ValueError(f"Duplicate edge between {u!r} and {v!r}.")
            if edge.source_endpoint not in ("TAIL", "ARROW", "CIRCLE") or edge.target_endpoint not in (
                "TAIL",
                "ARROW",
                "CIRCLE",
            ):
                raise ValueError(
                    f"Unsupported endpoint marks ({edge.source_endpoint!r}, {edge.target_endpoint!r})."
                )
            if edge.source_endpoint == "TAIL" and edge.target_endpoint == "TAIL":
                has_undirected = True

            adj[u].add(v)
            adj[v].add(u)
            endpoints[(u, v)] = edge.source_endpoint
            endpoints[(v, u)] = edge.target_endpoint

        return cls(
            variables=report.variables,
            adj=adj,
            endpoints=endpoints,
            has_undirected_edges=has_undirected,
        )

    def ep(self, node: str, neighbor: str) -> EndpointMark:
        """Return endpoint mark at `node` on edge {node, neighbor}."""
        return self.endpoints[(node, neighbor)]

    def is_directed(self, src: str, dst: str) -> bool:
        """Return True iff edge is definite `src --> dst`."""
        return (src, dst) in self.endpoints and (
            self.ep(src, dst) == "TAIL" and self.ep(dst, src) == "ARROW"
        )

    def is_possibly_directed_step(self, src: str, dst: str) -> bool:
        """Return True iff edge allows a possibly directed step from `src` to `dst`."""
        return (src, dst) in self.endpoints and (
            self.ep(src, dst) in ("TAIL", "CIRCLE")
            and self.ep(dst, src) in ("ARROW", "CIRCLE")
        )

    def definite_descendants(self, start: str) -> set[str]:
        """All nodes reachable from `start` via definite `-->` edges (including `start`)."""
        visited: set[str] = {start}
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            for nxt in self.adj[cur]:
                if nxt not in visited and self.is_directed(cur, nxt):
                    visited.add(nxt)
                    queue.append(nxt)
        return visited

    def possible_descendants(self, start: str) -> set[str]:
        """All nodes reachable from `start` via possibly directed paths (including `start`)."""
        visited: set[str] = {start}
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            for nxt in self.adj[cur]:
                if nxt not in visited and self.is_possibly_directed_step(cur, nxt):
                    visited.add(nxt)
                    queue.append(nxt)
        return visited

    def possible_ancestors(self, start: str) -> set[str]:
        """All nodes from which `start` is reachable via possibly directed paths."""
        visited: set[str] = {start}
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            for prev in self.adj[cur]:
                if prev not in visited and self.is_possibly_directed_step(prev, cur):
                    visited.add(prev)
                    queue.append(prev)
        return visited

    def is_visible_directed_edge(self, src: str, dst: str) -> bool:
        """Check Zhang (2008) / Perkovic et al. (2018) visibility for `src --> dst`."""
        if not self.is_directed(src, dst):
            return False

        # Witness V not adjacent to dst (and V != src, dst) via direct *-> src or collider path
        visited_parents: set[str] = set()
        queue: deque[str] = deque()

        for nb in self.adj[src]:
            if nb == dst:
                continue
            if self.ep(src, nb) == "ARROW":
                if nb not in self.adj[dst]:
                    return True
                if self.ep(nb, src) == "ARROW" and self.is_directed(nb, dst):
                    visited_parents.add(nb)
                    queue.append(nb)

        while queue:
            cur = queue.popleft()
            for nb in self.adj[cur]:
                if nb == src or nb == dst:
                    continue
                if self.ep(cur, nb) == "ARROW":
                    if nb not in self.adj[dst]:
                        return True
                    if (
                        nb not in visited_parents
                        and self.ep(nb, cur) == "ARROW"
                        and self.is_directed(nb, dst)
                    ):
                        visited_parents.add(nb)
                        queue.append(nb)

        return False

    def proper_possibly_directed_paths(
        self, treatment: str, outcome: str
    ) -> list[tuple[str, ...]]:
        """Enumerate all simple proper possibly directed paths from treatment to outcome."""
        paths: list[tuple[str, ...]] = []

        def _dfs(cur: str, path: list[str], seen: set[str]) -> None:
            if cur == outcome:
                paths.append(tuple(path))
                return
            for nxt in sorted(self.adj[cur]):
                if nxt in seen:
                    continue
                if self.is_possibly_directed_step(cur, nxt):
                    seen.add(nxt)
                    path.append(nxt)
                    _dfs(nxt, path, seen)
                    path.pop()
                    seen.remove(nxt)

        _dfs(treatment, [treatment], {treatment})
        return paths

    def is_amenable(self, treatment: str, outcome: str) -> tuple[bool, tuple[str, ...]]:
        """Check PAG amenability relative to (treatment, outcome)."""
        causal_paths = self.proper_possibly_directed_paths(treatment, outcome)
        reasons: list[str] = []
        for path in causal_paths:
            first_next = path[1]
            if not self.is_directed(treatment, first_next):
                reasons.append(
                    f"Non-amenable causal path { ' -> '.join(path) }: first edge "
                    f"({treatment}, {first_next}) is not definite directed."
                )
            elif not self.is_visible_directed_edge(treatment, first_next):
                reasons.append(
                    f"Non-amenable causal path { ' -> '.join(path) }: first edge "
                    f"{treatment} --> {first_next} is invisible."
                )
        return len(reasons) == 0, tuple(reasons)

    def forbidden_set(self, treatment: str, outcome: str) -> set[str]:
        """Compute Forb(treatment, outcome, P) = union of PossDe(W) for W on causal paths (W != treatment)."""
        causal_paths = self.proper_possibly_directed_paths(treatment, outcome)
        cn: set[str] = set()
        for path in causal_paths:
            cn.update(path[1:])
        forb: set[str] = set()
        for node in cn:
            forb.update(self.possible_descendants(node))
        return forb

    def is_definite_status_node(self, prev_node: str, node: str, next_node: str) -> tuple[bool, bool]:
        """Return (is_definite_status, is_definite_collider) for internal node."""
        ep_left = self.ep(node, prev_node)
        ep_right = self.ep(node, next_node)
        if ep_left == "ARROW" and ep_right == "ARROW":
            return True, True
        if ep_left == "TAIL" or ep_right == "TAIL":
            return True, False
        if ep_left == "CIRCLE" and ep_right == "CIRCLE" and next_node not in self.adj[prev_node]:
            return True, False
        return False, False

    def definite_status_non_causal_paths(
        self, treatment: str, outcome: str
    ) -> list[tuple[tuple[str, ...], list[tuple[str, bool]]]]:
        """Enumerate simple definite-status non-causal paths with per-internal-node collider flags."""
        causal_set = set(self.proper_possibly_directed_paths(treatment, outcome))
        results: list[tuple[tuple[str, ...], list[tuple[str, bool]]]] = []

        def _dfs(cur: str, path: list[str], seen: set[str]) -> None:
            if cur == outcome:
                t_path = tuple(path)
                if t_path in causal_set:
                    return
                node_flags: list[tuple[str, bool]] = []
                for idx in range(1, len(t_path) - 1):
                    is_def, is_col = self.is_definite_status_node(
                        t_path[idx - 1], t_path[idx], t_path[idx + 1]
                    )
                    if not is_def:
                        return
                    node_flags.append((t_path[idx], is_col))
                results.append((t_path, node_flags))
                return

            for nxt in sorted(self.adj[cur]):
                if nxt in seen:
                    continue
                seen.add(nxt)
                path.append(nxt)
                _dfs(nxt, path, seen)
                path.pop()
                seen.remove(nxt)

        _dfs(treatment, [treatment], {treatment})
        return results


def is_valid_adjustment_set(
    discovery_report: DiscoveryReport,
    treatment: str,
    outcome: str,
    adjustment_set: Collection[str],
) -> tuple[bool, tuple[str, ...]]:
    """Validate whether `adjustment_set` satisfies the formal PAG GAC for (treatment, outcome)."""
    if treatment == outcome:
        raise ValueError("treatment and outcome must be distinct variables.")
    if treatment not in discovery_report.variables or outcome not in discovery_report.variables:
        raise ValueError("treatment and outcome must exist in discovery_report.variables.")

    z_set = set(adjustment_set)
    unknown_z = z_set - set(discovery_report.variables)
    if unknown_z:
        raise ValueError(f"adjustment_set contains unknown variables: {sorted(unknown_z)}.")
    if treatment in z_set or outcome in z_set:
        return False, ("adjustment_set cannot contain treatment or outcome.",)

    pag = _PAGView.from_report(discovery_report)
    if pag.has_undirected_edges:
        return False, ("Undirected '---' edges are not supported by PAG GAC.",)

    amenable, amenability_reasons = pag.is_amenable(treatment, outcome)
    if not amenable:
        return False, amenability_reasons

    forb = pag.forbidden_set(treatment, outcome)
    forb_overlap = sorted(z_set & forb)
    if forb_overlap:
        return False, (
            f"adjustment_set intersects forbidden set Forb({treatment}, {outcome}): {forb_overlap}.",
        )

    de_cache: dict[str, set[str]] = {}
    non_causal_paths = pag.definite_status_non_causal_paths(treatment, outcome)
    for path, node_flags in non_causal_paths:
        blocked = False
        for node, is_collider in node_flags:
            if not is_collider:
                if node in z_set:
                    blocked = True
                    break
            else:
                if node not in de_cache:
                    de_cache[node] = pag.definite_descendants(node)
                if not (de_cache[node] & z_set):
                    blocked = True
                    break
        if not blocked:
            return False, (
                f"Definite-status non-causal path {' -- '.join(path)} is not blocked by {sorted(z_set)}.",
            )

    return True, ()


def _verify_scm_report_compatibility(
    scm: PartialSCM, discovery_report: DiscoveryReport
) -> None:
    """Verify PartialSCM and DiscoveryReport match in metadata and variables."""
    if scm.variables != discovery_report.variables:
        raise ValueError(
            "PartialSCM.variables does not match DiscoveryReport.variables."
        )
    meta = scm.discovery_metadata
    if (
        meta.status != discovery_report.status
        or meta.algorithm != discovery_report.algorithm
        or meta.ci_test != discovery_report.ci_test
        or meta.alpha != discovery_report.alpha
        or meta.n_rows_input != discovery_report.n_rows_input
        or meta.n_rows_used != discovery_report.n_rows_used
        or meta.enforce_setpoint_tiers != discovery_report.enforce_setpoint_tiers
        or meta.regime_label != discovery_report.regime_label
    ):
        raise ValueError(
            "PartialSCM.discovery_metadata does not match the supplied DiscoveryReport."
        )


class InterventionIdentifier:
    """Conservative, formal PAG-GAC intervention identifier."""

    def identify(
        self,
        scm: PartialSCM,
        discovery_report: DiscoveryReport,
        treatment: str,
        outcome: str,
        *,
        effect_type: EffectType = "total",
        candidate_adjustment_set: Collection[str] | None = None,
    ) -> InterventionIdentificationResult:
        """Evaluate formal GAC identifiability for (treatment -> outcome) in a PAG."""
        if not isinstance(scm, PartialSCM):
            raise TypeError("scm must be a PartialSCM.")
        if not isinstance(discovery_report, DiscoveryReport):
            raise TypeError("discovery_report must be a DiscoveryReport.")
        if treatment == outcome:
            raise ValueError("treatment and outcome must be distinct variables.")

        _verify_scm_report_compatibility(scm, discovery_report)

        latent_rep = discovery_report.algorithm == "fci"
        base_assumptions = tuple(scm.assumptions) + (
            "Total causal effect identification evaluated via PAG Generalized Adjustment Criterion (GAC).",
        )

        if (
            scm.status == "INSUFFICIENT_DATA"
            or discovery_report.status == "INSUFFICIENT_DATA"
            or treatment not in discovery_report.variables
            or outcome not in discovery_report.variables
        ):
            missing = [
                v
                for v in (treatment, outcome)
                if v not in discovery_report.variables
            ]
            reason = (
                f"Missing required variable(s) in graph: {missing}."
                if missing
                else "Discovery or SCM status is INSUFFICIENT_DATA."
            )
            return InterventionIdentificationResult(
                treatment=treatment,
                outcome=outcome,
                effect_type=effect_type,
                method="pag_gac_v1",
                status="INSUFFICIENT_INFORMATION",
                adjustment_set=None,
                assumptions=base_assumptions,
                reasoning=(reason,),
                model_id=scm.model_id,
                schema_version=scm.schema_version,
                latent_confounding_represented=latent_rep,
                rigour="UNSUPPORTED",
            )

        if effect_type != "total":
            return InterventionIdentificationResult(
                treatment=treatment,
                outcome=outcome,
                effect_type=effect_type,
                method="pag_gac_v1",
                status="UNSUPPORTED",
                adjustment_set=None,
                assumptions=base_assumptions,
                reasoning=(
                    "Direct-effect identification is unsupported; only total causal effects are evaluated.",
                ),
                model_id=scm.model_id,
                schema_version=scm.schema_version,
                latent_confounding_represented=latent_rep,
                rigour="UNSUPPORTED",
            )

        pag = _PAGView.from_report(discovery_report)
        possibly_directed_path_exists = bool(
            pag.proper_possibly_directed_paths(treatment, outcome)
        )
        if pag.has_undirected_edges:
            return InterventionIdentificationResult(
                treatment=treatment,
                outcome=outcome,
                effect_type=effect_type,
                method="pag_gac_v1",
                status="UNSUPPORTED",
                adjustment_set=None,
                assumptions=base_assumptions,
                reasoning=(
                    "Graph contains undirected '---' edges; formal PAG GAC requires FCI PAG endpoints.",
                ),
                model_id=scm.model_id,
                schema_version=scm.schema_version,
                latent_confounding_represented=latent_rep,
                rigour="UNSUPPORTED",
            )

        amenable, amenability_reasons = pag.is_amenable(treatment, outcome)
        if not amenable:
            return InterventionIdentificationResult(
                treatment=treatment,
                outcome=outcome,
                effect_type=effect_type,
                method="pag_gac_v1",
                status="UNSUPPORTED",
                adjustment_set=None,
                assumptions=base_assumptions,
                reasoning=amenability_reasons,
                model_id=scm.model_id,
                schema_version=scm.schema_version,
                latent_confounding_represented=latent_rep,
                rigour="UNSUPPORTED",
            )

        if candidate_adjustment_set is not None:
            cand = tuple(sorted(set(candidate_adjustment_set)))
            ok, reasons = is_valid_adjustment_set(
                discovery_report, treatment, outcome, cand
            )
            if ok:
                res = InterventionIdentificationResult(
                    treatment=treatment,
                    outcome=outcome,
                    effect_type=effect_type,
                    method="pag_gac_v1",
                    status="IDENTIFIED",
                    adjustment_set=cand,
                    assumptions=base_assumptions,
                    reasoning=(
                        f"Caller-supplied adjustment set {list(cand)} satisfies PAG amenability, forbidden-set exclusion, and definite-status non-causal path blocking.",
                    )
                    + (
                        (
                            "The supplied learned PAG contains no possibly directed path from treatment to outcome; a missing adjacency is not proof of a true zero effect.",
                        )
                        if not possibly_directed_path_exists
                        else ()
                    ),
                    model_id=scm.model_id,
                    schema_version=scm.schema_version,
                    latent_confounding_represented=latent_rep,
                    rigour="FORMAL",
                    possibly_directed_path_exists=possibly_directed_path_exists,
                )
                json.dumps(res.to_dict(), allow_nan=False)
                return res
            return InterventionIdentificationResult(
                treatment=treatment,
                outcome=outcome,
                effect_type=effect_type,
                method="pag_gac_v1",
                status="UNSUPPORTED",
                adjustment_set=None,
                assumptions=base_assumptions,
                reasoning=reasons,
                model_id=scm.model_id,
                schema_version=scm.schema_version,
                latent_confounding_represented=latent_rep,
                rigour="UNSUPPORTED",
            )

        # Constructive GAC candidate: Adjust(X, Y, P) = (PossAn(X) | PossAn(Y)) \ ({X, Y} | Forb(X, Y, P))
        forb = pag.forbidden_set(treatment, outcome)
        poss_an = pag.possible_ancestors(treatment) | pag.possible_ancestors(outcome)
        z_cand = tuple(sorted(poss_an - ({treatment, outcome} | forb)))

        # Independently validate candidate using the same GAC validator
        ok, reasons = is_valid_adjustment_set(
            discovery_report, treatment, outcome, z_cand
        )
        if ok:
            res = InterventionIdentificationResult(
                treatment=treatment,
                outcome=outcome,
                effect_type=effect_type,
                method="pag_gac_v1",
                status="IDENTIFIED",
                adjustment_set=z_cand,
                assumptions=base_assumptions,
                reasoning=(
                    f"Constructive PAG adjustment set {list(z_cand)} verified via formal GAC (amenability, forbidden set, and definite-status non-causal path blocking).",
                )
                + (
                    (
                        "The supplied learned PAG contains no possibly directed path from treatment to outcome; a missing adjacency is not proof of a true zero effect.",
                    )
                    if not possibly_directed_path_exists
                    else ()
                ),
                model_id=scm.model_id,
                schema_version=scm.schema_version,
                latent_confounding_represented=latent_rep,
                rigour="FORMAL",
                possibly_directed_path_exists=possibly_directed_path_exists,
            )
            json.dumps(res.to_dict(), allow_nan=False)
            return res

        return InterventionIdentificationResult(
            treatment=treatment,
            outcome=outcome,
            effect_type=effect_type,
            method="pag_gac_v1",
            status="UNSUPPORTED",
            adjustment_set=None,
            assumptions=base_assumptions,
            reasoning=reasons + (
                "No valid GAC adjustment set found; non-adjustment identification (e.g., PAG-ID*) is not implemented.",
            ),
            model_id=scm.model_id,
            schema_version=scm.schema_version,
            latent_confounding_represented=latent_rep,
            rigour="UNSUPPORTED",
        )
