# Empirical inputs and attribution

The experiments use synthetic ER, BA and WS networks, the unweighted native
34-node Karate graph supplied by NetworkX, and the bundled pre-existing
`contact-high-school.json` event-incidence representation.

High-school source citation in the manuscript:

R. Mastrandrea, J. Fournet and A. Barrat, “Contact patterns in a high school:
A comparison between data collected using wearable sensors, contact diaries and
friendship surveys,” PLOS ONE 10(9), e0136497 (2015).
DOI: https://doi.org/10.1371/journal.pone.0136497.

The original loader ranks nodes by participation in three-person events, then by
total event participation, and finally by the node identifier. It keeps 100
nodes and retains source events fully contained in that set. Two-person events
define the pair background, and three-person events define the triple support.
Larger events are excluded. The original incidence file and loader are retained
to preserve the exact selection and node ordering used for the archived runs.

Karate graph source: W. W. Zachary, “An information flow model for conflict and
fission in small groups,” Journal of Anthropological Research 33(4), 452–473
(1977); accessed through `networkx.karate_club_graph()`, with weights discarded.

Empirical data supply topology. The response dynamics, baselines, coefficients
and applied inputs in this paper are simulated; these are not measured biological
or social response trajectories.

This is a private preparation package. The source archive did not provide a
separate redistribution-license notice for the bundled high-school representation.
Its upstream representation/provenance and redistribution terms still need to be
resolved before a public GitHub release. No code license selected later should
be assumed to grant rights to third-party data. The original citation is retained
and no dataset license has been invented.
