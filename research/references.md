# References

Literature cited in `config/params.yaml`, `docs/method.md` and the hypotheses. Datasets are not listed here;
they are described in `docs/data.md` and `data/catalog/`.

Links checked on 2026-11-16.

## Capacity and service level (stage 5)

- **Schuijbroek, J., Hampshire, R. C. & van Hoeve, W.-J. (2017).** Inventory rebalancing and vehicle routing in
  bike sharing systems. *European Journal of Operational Research* 257(3), 992–1004.
  [doi:10.1016/j.ejor.2016.08.029](https://doi.org/10.1016/j.ejor.2016.08.029) ·
  [author preprint](https://www.andrew.cmu.edu/user/vanhoeve/papers/bike_sharing_final_draft_EJOR.pdf).
  Used for: `capacity.overflow_probability_eps` high (type-2 service level 85%, Sect. 3).
- **New York City Comptroller, Bureau of Policy and Organizing (2023).** Riding Forward: overhauling the city
  bike-share contract for more reliable and equitable service. November 2023.
  [report page](https://comptroller.nyc.gov/reports/riding-forward/) ·
  [PDF](https://comptroller.nyc.gov/wp-content/uploads/documents/Riding-Forward.pdf).
  Used for: `capacity.overflow_probability_eps` low (contract: station usable ≥ 98% of peak hours, Figure 8)
  and mode (typical Manhattan stations below 59th St unavailable 5% of peak time, June–July 2023).
- **Eick, S. G., Massey, W. A. & Whitt, W. (1993).** The physics of the M_t/G/∞ queue. *Operations Research*
  41(4), 731–742. [doi:10.1287/opre.41.4.731](https://doi.org/10.1287/opre.41.4.731).
  Used for: hour-by-hour occupancy model (M_t/M/∞).

## Time of day and direction (stages 3, 5)

- **Cambridge Systematics et al. (2012).** NCHRP Report 716: Travel Demand Forecasting: Parameters and
  Techniques. Transportation Research Board.
  [publication page](https://nap.nationalacademies.org/catalog/14665).
  Used for: `direction_profile` (Appendix C, Table C.11, pp. C-22, C-25); H7 peak windows.
- **Spatio-temporal differences in bike sharing usage: a tale of six cities (2024).** arXiv:2412.19294.
  [arXiv](https://arxiv.org/abs/2412.19294).
  Used for: shape of `daily_profile.base` (weekday peaks 7–9 and 16–18 h).
- **infas, DLR, IVT & infas 360 (2018).** Mobilität in Deutschland – MiD 2017: Ergebnisbericht and
  Tabellarische Grundauswertung. Bundesministerium für Verkehr und digitale Infrastruktur.
  [publications](https://www.mobilitaet-in-deutschland.de/archive/publikationen2017.html).
  Used for: trip purposes (Abb. 33), trips per person (Tab. 3).

## Demand level and fleet (stages 3, 5)

- **Cycling Industries Europe (2024).** Shared Ambition 2024: Benchmarking Bike Sharing in 148 Cities (data
  for 2023).
  [PDF](https://cyclingindustries.com/fileadmin/CIE_Bike_Sharing_2024_Report.pdf).
  Used for: `bikeshare_share.target_share_of_trips`, `capacity.trips_per_bike_day`.
- **Krauss, K. & Scherf, C. (2020).** Zweirad-Sharing nach Raumtypen bis 2050. *Internationales
  Verkehrswesen* 72(1), 75.
  [PDF](https://www.isi.fraunhofer.de/content/dam/isi/dokumente/ccn/2020/krauss-scherf_iv_2020_zweiradsharing_raumtypen.pdf).
  Used for: the higher 2030/2050 bike-share level in the sensitivity run.

## Trip length and distance decay (stage 3)

- **Iacono, M., Krizek, K. & El-Geneidy, A. (2008).** Access to Destinations: How Close is Close Enough?
  Estimating Accurate Distance Decay Functions for Multiple Modes and Different Purposes. Minnesota DOT,
  report MN/RC 2008-11.
  [record](https://hdl.handle.net/11299/151329).
  Used for: distance decay by purpose (Tab. 11, bicycle).
- **Jensen, P., Rouquier, J.-B., Ovtracht, N. & Robardet, C. (2010).** Characterizing the speed and paths of
  shared bicycle use in Lyon. *Transportation Research Part D* 15(8), 522–524.
  [doi:10.1016/j.trd.2010.07.002](https://doi.org/10.1016/j.trd.2010.07.002).
  Used for: bike-share trip length (mean 2.49 km).
- **University of Twente student thesis, essay 93622.** Rotterdam bike-share trip lengths.
  [record](https://essay.utwente.nl/essays/93622).
  Used for: bike-share median trip length (`bikeshare_share.target_median_trip_km` low).

## Route choice and walking access (stages 2, 4)

- **Kabra, A., Belavina, E. & Girotra, K. (2020).** Bike-share systems: accessibility and availability.
  *Management Science* 66(9), 3803–3824.
  [doi:10.1287/mnsc.2019.3407](https://doi.org/10.1287/mnsc.2019.3407).
  Used for: `logit_lambda`, `half_access_walk_min`, walking cut-off (Table 2).
- **Ben-Akiva, M. & Lerman, S. R. (1985).** Discrete Choice Analysis: Theory and Application to Travel Demand.
  MIT Press. Used for: bound on the size-variable coefficient (`logit_mu` high).

## Parking space design (stage 5)

- **FGSV (2012).** Hinweise zum Fahrradparken. Forschungsgesellschaft für Straßen- und Verkehrswesen. Values as
  cited by the Stadt Salzburg "Fahrradparken" guideline; Austrian RVS values as summarised by Land Tirol,
  "Abstellanlagen für Fahrräder".
  Used for: `capacity.area_m2_per_space`.

## Siting and uncertainty (stage 6)

Bibliographic data checked against Crossref on 2026-11-19. Used for: "Related work" in `docs/method.md`
(positioning of the method; no parameter values come from these works).

- **Church, R. & ReVelle, C. (1974).** The maximal covering location problem. *Papers of the Regional Science
  Association* 32(1), 101–118. [doi:10.1007/BF01942293](https://doi.org/10.1007/BF01942293).
  Used for: base model (maximal covering).
- **Hodgson, M. J. (1990).** A flow-capturing location-allocation model. *Geographical Analysis* 22(3), 270–279.
  [doi:10.1111/j.1538-4632.1990.tb00210.x](https://doi.org/10.1111/j.1538-4632.1990.tb00210.x).
  Used for: covering flows instead of points.
- **Kuby, M. & Lim, S. (2005).** The flow-refueling location problem for alternative-fuel vehicles.
  *Socio-Economic Planning Sciences* 39(2), 125–145.
  [doi:10.1016/j.seps.2004.03.001](https://doi.org/10.1016/j.seps.2004.03.001).
  Used for: flow coverage that needs facilities at several points of a trip.
- **Liu, H.-C., Tong, D. & Kuby, M. (2024).** The Flow Termini Coverage Model for locating bike-sharing stations.
  *Annals of the American Association of Geographers* 114(8), 1668–1680.
  [doi:10.1080/24694452.2024.2313495](https://doi.org/10.1080/24694452.2024.2313495).
  Used for: closest model (a trip is covered only with a station at both ends; binary coverage).
- **Frade, I. & Ribeiro, A. (2015).** Bike-sharing stations: a maximal covering location approach.
  *Transportation Research Part A* 82, 216–227.
  [doi:10.1016/j.tra.2015.09.014](https://doi.org/10.1016/j.tra.2015.09.014).
  Used for: MCLP applied to bike-sharing stations.
- **Lin, J.-R. & Yang, T.-H. (2011).** Strategic design of public bicycle sharing systems with service level
  constraints. *Transportation Research Part E* 47(2), 284–294.
  [doi:10.1016/j.tre.2010.09.004](https://doi.org/10.1016/j.tre.2010.09.004).
  Used for: bike-sharing station location with origin-destination demand.
- **Benati, S. & Hansen, P. (2002).** The maximum capture problem with random utilities: problem formulation and
  algorithms. *European Journal of Operational Research* 143(3), 518–530.
  [doi:10.1016/S0377-2217(01)00340-X](https://doi.org/10.1016/S0377-2217(01)00340-X).
  Used for: facility location with logit choice.
- **Ljubić, I. & Moreno, E. (2018).** Outer approximation and submodular cuts for maximum capture facility location
  problems with random utilities. *European Journal of Operational Research* 266(1), 46–56.
  [doi:10.1016/j.ejor.2017.09.023](https://doi.org/10.1016/j.ejor.2017.09.023).
  Used for: exact methods for logit access (further work).
- **Kouvelis, P. & Yu, G. (1997).** Robust Discrete Optimization and Its Applications. Nonconvex Optimization and
  Its Applications 14, Kluwer. [doi:10.1007/978-1-4757-2620-6](https://doi.org/10.1007/978-1-4757-2620-6).
  Used for: scenario regret and minimax regret.
- **Snyder, L. V. (2006).** Facility location under uncertainty: a review. *IIE Transactions* 38(7), 547–564.
  [doi:10.1080/07408170500216480](https://doi.org/10.1080/07408170500216480).
  Used for: stochastic vs. robust facility location.
- **Kleywegt, A. J., Shapiro, A. & Homem-de-Mello, T. (2002).** The sample average approximation method for
  stochastic discrete optimization. *SIAM Journal on Optimization* 12(2), 479–502.
  [doi:10.1137/S1052623499363220](https://doi.org/10.1137/S1052623499363220).
  Used for: the stricter alternative to three scenarios (a limitation).
