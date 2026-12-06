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

Data license and attribution: the cited Mastrandrea et al. article is distributed
under the Creative Commons Attribution 4.0 International (CC BY 4.0) license and
states that all underlying data are available in the article and its Supporting
Information. The bundled event-incidence representation is used as a network
backbone; the response dynamics and inputs are simulated. Please cite the source
article when using the data. This data license is separate from the license for
the SPCR source code.

- Source article: https://doi.org/10.1371/journal.pone.0136497
- Article license: https://creativecommons.org/licenses/by/4.0/
