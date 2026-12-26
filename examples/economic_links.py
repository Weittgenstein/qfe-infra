"""Synthetic issuer. Compare conditional value and a separate physical forecast."""
from qfe_infra.corporate.valuation import dcf
from qfe_infra.integration import Observation, Quantity
from qfe_infra.relationships import effective_quarterly_rate, expected_return, firm_cash_flow


def study():
    end = "2025-03-31T20:00Z"
    cutoff = "2025-05-01T20:00Z"

    def fact(name, spec, amount, method=""):
        return Observation("X", name, spec, amount, cutoff if spec.population == "equity" else end, cutoff, cutoff, "synthetic",
                           "assumed" if method else "observable", method)

    flow = Quantity("USD", "quarter", "flow", "issuer", "nominal")
    base = firm_cash_flow(fact("nopat", flow, 120), fact("capex", flow, 40),
                          fact("depreciation", flow, 20), fact("change_in_nwc", flow, 5),
                          as_of=cutoff)
    rate = Quantity("effective decimal", "year", "rate", "issuer", "nominal")
    annual = fact("effective_yield", rate, .08, "Constant nominal WACC")
    quarter = effective_quarterly_rate(annual, as_of=cutoff)
    # Project assumptions: repeat the last flow for one year and close with
    # no residual assets. Enterprise value has no automatic per-share meaning.
    value = dcf([base.value]*4, quarter.value)

    spot = Quantity("USD/share", "session", "price", "equity", "nominal")
    price = Quantity("USD/share", "63 sessions", "price", "equity", "nominal", "P")
    payout = Quantity("USD/share", "63 sessions", "flow", "equity", "nominal", "P")
    view = expected_return(fact("spot", spot, 40),
                           fact("exit_price", price, 41, "Physical mean exit quote"),
                           fact("payout", payout, .5, "Cash paid at exit"),
                           horizon=63, as_of=cutoff)
    return base.value, value, view.value


if __name__ == "__main__":
    print(study())
