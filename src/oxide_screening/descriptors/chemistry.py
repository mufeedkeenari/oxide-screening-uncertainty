"""Formal ionic descriptors for a strict ternary parent composition."""

import json
import math
from itertools import product
from statistics import mean

from pymatgen.core import Element

# Keys used in pymatgen's tabulation of Shannon effective ionic radii.
COORDINATIONS = (
    "",
    "I",
    "II",
    "III",
    "IV",
    "V",
    "VI",
    "VII",
    "VIII",
    "IX",
    "X",
    "XI",
    "XII",
    "XIII",
    "XIV",
)


class DescriptorIssue(ValueError):
    """A chemistry or data ambiguity that prevents a point estimate."""

    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


def cations(amounts):
    if (
        len(amounts) != 3
        or not math.isclose(amounts.get("O", 0), 3, abs_tol=1e-8)
        or any(
            not math.isclose(n, 1, abs_tol=1e-8)
            for el, n in amounts.items()
            if el != "O"
        )
    ):
        raise DescriptorIssue("FORMULA_OUTSIDE_PARENT_ABO3", json.dumps(amounts))
    return [Element(s) for s in sorted(set(amounts) - {"O"})]


def assign_charges(elements, policy):
    """Take charge-neutral pairs with the fewest non-common states; hold ties."""
    common = [set(el.common_oxidation_states) for el in elements]
    states = (
        [el.oxidation_states for el in elements]
        if (policy["allow_positive_fallback_states"])
        else common
    )
    choices = []
    for charges in product(*states):
        if min(charges) <= 0 or sum(charges) != policy["required_total_cation_charge"]:
            continue
        cost = sum(q not in typical for q, typical in zip(charges, common, strict=True))
        choices.append((cost, charges))
    if not choices:
        raise DescriptorIssue("NO_CHARGE_NEUTRAL_PAIR", str(elements))
    best = min(cost for cost, _ in choices)
    pairs = sorted(pair for cost, pair in choices if cost == best)
    if len(pairs) > 1:
        detail = [
            {el.symbol: q for el, q in zip(elements, pair, strict=True)}
            for pair in pairs
        ]
        raise DescriptorIssue("AMBIGUOUS_OXIDATION_PAIR", json.dumps(detail))
    ions = list(zip(elements, pairs[0], strict=True))
    return ions, ("positive_fallback" if best else "common_positive")


def shannon(ion):
    el, q = ion
    table = el.data.get("Shannon radii", {}).get(str(q), {})
    return {
        (cn, spin): entry["ionic_radius"]
        for cn, spins in table.items()
        for spin, entry in spins.items()
    }


def average_entries(ion):
    """Preserve oxidation-state keys for the sign-matched fallback mean."""
    el, q = ion
    return {str(k): float(v) for k, v in el.ionic_radii.items() if k * q > 0}


def assign_roles(ions, policy):
    """Use same-CN size ranges when possible, then nonoverlapping envelopes."""
    tables = [shannon(ion) for ion in ions]
    reference = COORDINATIONS[policy["preferred_B_coordination"]]
    matched = [
        [v for (cn, _), v in table.items() if cn == reference] for table in tables
    ]
    roles_source = f"same_coordination_{reference}"
    if not all(matched):
        matched = []
        roles_source = "tabulated_radius_envelopes"
        for ion, table in zip(ions, tables, strict=True):
            values = list(table.values())
            if not values and policy["allow_average_ionic_radius_fallback"]:
                values = list(average_entries(ion).values())
            if not values:
                raise DescriptorIssue("MISSING_RADIUS", f"{ion[0]}({ion[1]:+})")
            matched.append(values)
    bounds = [[min(v), max(v)] for v in matched]
    detail = {str(ion[0]): interval for ion, interval in zip(ions, bounds, strict=True)}
    method = f"{roles_source} {json.dumps(detail, sort_keys=True)}"
    if bounds[0][0] > bounds[1][1]:
        return ions[0], ions[1], method
    if bounds[1][0] > bounds[0][1]:
        return ions[1], ions[0], method
    raise DescriptorIssue("AMBIGUOUS_A_B_ASSIGNMENT", method)


def radius(ion, cn_number, policy):
    table = shannon(ion)
    coord = COORDINATIONS[cn_number]
    entries = {(cn, spin): v for (cn, spin), v in table.items() if cn == coord}
    method = "shannon_at_requested_CN"
    if len(entries) > 1:
        if not policy["allow_average_shannon_fallback"]:
            raise DescriptorIssue("AMBIGUOUS_SPIN_RADIUS", f"{ion} at {coord}")
        method = "shannon_mean_over_spin"
    if not entries and table and policy["allow_average_shannon_fallback"]:
        method = "shannon_mean_over_tabulated_CN_and_spin"
        entries = table
    details = {f"{cn}/{spin or 'unspecified'}": v for (cn, spin), v in entries.items()}
    if not details and policy["allow_average_ionic_radius_fallback"]:
        method = "mean_sign_matched_element_ionic_radii"
        details = average_entries(ion)
    if not details:
        raise DescriptorIssue("MISSING_RADIUS", f"{ion[0]}({ion[1]:+}) at {coord}")
    value = mean(details.values())
    if not math.isfinite(value) or value <= 0:
        raise DescriptorIssue("NONPOSITIVE_OR_NONFINITE_RADIUS", f"{ion}: {details}")
    return value, method, json.dumps(details, sort_keys=True)


def descriptors(amounts, config):
    policy = config["oxidation_states"]
    oxygen_q = policy["oxygen_oxidation_state"]
    if 3 * oxygen_q + policy["required_total_cation_charge"] != 0:
        raise ValueError("Configured charges are inconsistent with neutral ABO3")
    ions, charge_source = assign_charges(cations(amounts), policy)
    radii = config["ionic_radii"]
    a, b, role_source = assign_roles(ions, radii)
    row = {
        "A_element": a[0].symbol,
        "B_element": b[0].symbol,
        "A_oxidation_state": a[1],
        "B_oxidation_state": b[1],
        "O_oxidation_state": oxygen_q,
        "oxidation_state_source": charge_source,
        "A_B_assignment_source": role_source,
    }
    warnings = (
        ["OXIDATION_STATE_FALLBACK_USED"]
        if charge_source == "positive_fallback"
        else []
    )
    for site, ion in (("A", a), ("B", b), ("O", (Element("O"), oxygen_q))):
        r, method, details = radius(ion, radii[f"preferred_{site}_coordination"], radii)
        row[f"r_{site}"] = r
        row[f"r_{site}_source"] = method
        row[f"r_{site}_entries"] = details
        if method != "shannon_at_requested_CN":
            warnings.append(f"RADIUS_FALLBACK_USED_{site}")
    row["tolerance_factor"] = (row["r_A"] + row["r_O"]) / (
        math.sqrt(2) * (row["r_B"] + row["r_O"])
    )
    row["octahedral_factor"] = row["r_B"] / row["r_O"]
    bounds = config["descriptor_filters"]
    for name in ("tolerance_factor", "octahedral_factor"):
        if not bounds[f"{name}_min"] <= row[name] <= bounds[f"{name}_max"]:
            warnings.append(f"{name.upper()}_OUTSIDE_CONFIGURED_RANGE")
    row["warning_flags"] = "|".join(warnings)
    row["filter_reasons"] = (
        "MOLECULAR_OXYANION_DOMAIN_EXCLUSION"
        if b[0].symbol in config["molecular_oxyanion_b_elements"]
        else ""
    )
    return row
