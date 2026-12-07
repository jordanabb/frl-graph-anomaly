# Do graphs help find errors in school poverty data?

*By Jordan Abbott, for Stanford CS224W: Machine Learning with Graphs. Companion Colab linked at the end.*

**TL;DR.** We built a graph neural network to find reporting errors in school poverty data, and it lost to XGBoost. The interesting part is why. Training on freshly injected errors every step lifted the GNN from 0.51 to 0.71 macro AUPRC, and on the same raw inputs it beat trees by about 0.23. But XGBoost on hand-built, leave-one-out comparisons still led at 0.82. Our failure analysis traces the gap to three causes: the training objective, hub aggregates that include the node being judged, and edges that cannot see a school's whole history.

## Why school poverty data needs an error detector

If you study school segregation by income, you almost certainly use free and reduced-price lunch (FRL) counts. Every public school in the U.S. reports how many of its students qualify for subsidized meals to the NCES Common Core of Data (CCD). There is no other school-level poverty measure with national coverage going back decades, so FRL counts show up everywhere: segregation indices, school funding studies, accountability research.

The counts are also full of errors, and not random ones. While auditing the data we found patterns like these:

- **Texas, 2008 to 2011.** Many districts reported almost no FRL students, even in schools where most children are poor. A definition change in 2012 ended it.
- **West Virginia, 2013.** 48% of schools reported zero.
- **California, 2011.** Rates look shuffled among schools.
- **Community Eligibility Provision (CEP).** Since 2014, high-poverty schools can serve free meals to everyone. Many then report 100% FRL regardless of how many students actually qualify.

[[fig2_texas_example.png|Figure 1. A real error in our sample. Every school in this Texas district reports almost no FRL students until 2012, while Census child poverty (dashed) stays near 45%. No single school looks odd against its neighbors that year; the error shows in the district's history and against an outside anchor.]]

Errors like these bias segregation estimates in systematic directions. Today they are found by hand, by researchers who know which states and years to distrust.

### Why this is a graph problem

A reported FRL rate of 0.62 is not wrong on its own. It becomes suspicious only *relative to something*: the school's own history (it was 0.31 for five years), its district (every school says exactly 0.62), its state (half the state reports zero this year), or schools elsewhere that look like it. Every one of those comparisons is an edge.

There is a second, subtler reason. Shared errors hide from local comparison. If a district copies one rate to every school, each school agrees perfectly with its district neighbors. The error shows only one level up, in the *absence* of variation among a district's schools, or in a break from each school's past. That points to a heterogeneous, multi-level, temporal graph, which is the kind of structure CS224W is about.

So we asked a simple question: **does message passing find these errors better than gradient-boosted trees on hand-built features?** This post walks through the data, the graph, the model, the results, and a failure analysis of why the answer turned out to be "not yet".

## Data and task

### The panel

We built a school-year panel from the CCD covering 10 states from 2008 to 2023: 509,592 reported school-years. Each row has the FRL count, enrollment, race, and school traits. We join two outside sources:

- **Census SAIPE** district child poverty. CEP cannot change it, so it is an anchor the errors cannot move.
- **Food Research & Action Center (FRAC)** lists of CEP schools, matched to CCD by a scored match because their IDs are unreliable.

Schools change NCES IDs more often than you would expect, so a persistent school ID links 1,796 ID changes and leaves ambiguous matches unlinked. Missing-data codes are kept and never scored. Reported zeros are scored, since many of them are errors.

All results in this post use a development sample that keeps whole districts, with all their years, from Texas, New York, New Mexico and West Virginia: **35,288 school-years from 2,698 schools.**

### Labels we can trust: synthetic errors

Nobody has labeled which FRL values are wrong, and the real errors we can find by hand are biased toward the obvious ones. So we follow standard practice in anomaly detection benchmarks and *inject* errors with known labels.

First we define a **clean base**: the 47% of records that pass rule, CEP and stability screens. Clean records serve as negatives and as the records we corrupt. Then we write five error types into them, each modeled on something the audit found:

[[table1_error_types.png|Table 1. The five injected error types.]]

A record counts as an error only if its rate moved by at least 5 percentage points. Smaller changes are dropped from both training and evaluation. The project also injects state-wide zeros, which every method catches and which are tested on held-out states, so this post leaves them out.

### The task and the metric

The task is **node classification**: for each school-year node, output a score for how likely its reported FRL value is wrong.

We split by **whole districts**, five parts stratified by state: test on one, validate on the next, train on the rest. A school's full history and its whole district stay on one side, so a model cannot learn one district's quirks and meet them again at test time. Errors are injected separately into each side.

The main metric is **macro AUPRC**. For each error type we compute the area under the precision-recall curve of that type's errors against the clean negatives, then average the five types equally. Errors are rare and types differ a lot in how many records they touch, so plain accuracy or pooled AUPRC would mostly measure the most common type. We also report recall at a 1% false-flag rate, which matches how the scores would be used: a researcher reviews the top of the list.

## The graph and the model

### A heterogeneous temporal graph

Every school-year is a node, and so is every district-year and state-year. Each comparison a human auditor would make becomes a relation:

[[table2_relations.png|Table 2. The seven relations and the errors each should expose.]]

Two design choices protect the graph from the errors it is meant to find. Peer edges are chosen on non-FRL traits only (poverty, size, race, grade level, locale, charter status), so a corrupted FRL value cannot change who a school's peers are. And peers always come from other districts, so a district-wide error cannot contaminate them.

[[fig1_graph_schema.png|Figure 2. The graph schema around one school-year (School 1, 2016). Temporal edges link a school's adjacent years, hub edges link it to its district-year and state-year, peer edges reach similar schools in other districts, and lockstep edges join same-district schools with nearly identical rates.]]

In PyTorch Geometric this is a `HeteroData` object. The core of the builder looks like this:

```python
g = HeteroData()
g["school"].x = torch.as_tensor(school_features(d), dtype=torch.float)   # 18 raw attributes

# Every school-year belongs to one district-year node and one state-year node.
district = d.groupby(["leaid", "year"]).ngroup().to_numpy()
state = d.groupby(["fips", "year"]).ngroup().to_numpy()
n_district = district.max() + 1

# Hub inputs carry only context an FRL error cannot change: SAIPE poverty and size.
pov = pd.Series(d.saipe_pov.to_numpy()).groupby(district).mean().fillna(0.0).to_numpy()
g["district"].x = torch.as_tensor(np.column_stack([pov, np.log1p(np.bincount(district)) / 6.0]), dtype=torch.float)
g["state"].x = torch.as_tensor(np.log1p(np.bincount(state))[:, None] / 10.0, dtype=torch.float)

earlier, later = temporal_edges(d)
g["school", "prev", "school"].edge_index = edge(earlier, later)    # message from last year
g["school", "next", "school"].edge_index = edge(later, earlier)    # message from next year
schools = np.arange(len(d))
g["school", "in_district", "district"].edge_index = edge(schools, district)
g["district", "has_school", "school"].edge_index = edge(district, schools)
district_state = pd.Series(state).groupby(district).first().to_numpy()
g["district", "in_state", "state"].edge_index = edge(np.arange(n_district), district_state)
g["state", "has_district", "district"].edge_index = edge(district_state, np.arange(n_district))
g["school", "peer", "school"].edge_index = edge(*peer_edges(d))
g["school", "lockstep", "school"].edge_index = edge(*lockstep_edges(d))
```

### Why a standard GNN is the wrong tool, and two fixes

A GCN or GraphSAGE layer averages neighbor states. That is a low-pass filter: it pulls each node toward its neighborhood. For anomaly detection that is exactly backwards, because the anomaly *is* the part that differs from the neighborhood. Tang et al. (2022) make the same point spectrally: anomalies live in high frequencies. We made two changes to a relational GCN (R-GCN; Schlichtkrull et al., 2018).

**1. Difference messages.** A message into a school carries the neighbor's state and its *difference* from the receiving school, so a deviation survives averaging:

[[equation.png|Equation 1. The difference-message update. Each relation r has its own weight W_r, and each message concatenates the neighbor's state with its difference from the receiving node.]]

In PyG this is a few lines in `message`, where `x_j` is the sender and `x_i` the receiver:

```python
class DiffConv(MessagePassing):
    """Relation-specific message W_r [h_u || h_u - h_v], averaged over neighbors."""

    def __init__(self, channels, use_diff=True):
        super().__init__(aggr="mean")
        self.use_diff = use_diff
        self.lin = nn.Linear(2 * channels if use_diff else channels, channels, bias=False)

    def forward(self, x, edge_index):
        x = (x, x) if isinstance(x, Tensor) else x          # (source states, target states)
        return self.propagate(edge_index, x=x, size=(x[0].size(0), x[1].size(0)))

    def message(self, x_j, x_i):
        return self.lin(torch.cat([x_j, x_j - x_i], dim=-1) if self.use_diff else x_j)
```

**2. Spread at hub nodes.** A district that copied one rate to every school has a perfectly normal *mean* and an abnormal *spread*: zero. A mean aggregator cannot see that. Following PNA (Corso et al., 2020), edges from schools up to a district, and from districts up to a state, aggregate with mean, standard deviation, min and max. PyG's `MultiAggregation` does this in one line:

```python
class HubConv(MessagePassing):
    """Members into a hub: mean, std, min and max of member states, then an MLP."""

    def __init__(self, channels, aggrs=("mean", "std", "min", "max")):
        super().__init__(aggr=MultiAggregation(list(aggrs), mode="cat"))
        self.mlp = nn.Sequential(nn.Linear(len(aggrs) * channels, channels), nn.ReLU(),
                                 nn.Linear(channels, channels))

    def forward(self, x, edge_index):
        x = (x, x) if isinstance(x, Tensor) else x
        return self.mlp(self.propagate(edge_index, x=x, size=(x[0].size(0), x[1].size(0))))

    def message(self, x_j):
        return x_j
```

`HeteroConv` then assigns the right operator to each relation, and the network stacks two residual layers:

```python
def _conv(edge_type, hidden):
    src, _, dst = edge_type
    if dst in {"district", "state"} and LEVEL[src] < LEVEL[dst]:
        return HubConv(hidden)                         # upward into a hub: spread matters
    return DiffConv(hidden, use_diff=dst == "school")  # into a school: differences matter

for conv, roots in zip(self.convs, self.roots):
    messages = conv(h, edges)                          # summed over relations per node type
    h = {t: h[t] + dropout(relu(roots[t](h[t]) + messages[t])) for t in h}
logit = self.head(h["school"])
```

We call this model the **difference R-GCN**. It has 64 hidden channels, two layers, dropout 0.2, and trains full-batch with Adam, because the whole training graph fits in one step.

### What we compared it against

The project compared ten graph methods, from fixed rules to learned networks: GraphSAGE, a plain R-GCN, a heterogeneous graph transformer (HGT), a band-pass GNN, a GRU plus GNN, a masked autoencoder, a lockstep (copy) detector, a factor graph, and XGBoost on graph summaries. This post focuses on the comparisons that explain the outcome:

- **XGBoost on raw node features.** The same 18 inputs a school node sees, with no graph. Does the graph add information?
- **XGBoost on graph summaries.** Raw features plus 1-hop and 2-hop neighbor aggregates along each relation, and hub statistics.
- **XGBoost on hand-built features.** 97 columns of comparisons an expert would compute: the school's gap from its own other years, from its district without it, and from its state without its district; the spread and ties within its district; the largest break anywhere in its history. Every one is **leave-one-out**: it never includes the record being judged.

## Training: the objective turned out to matter most

The loss is binary cross-entropy on school nodes, restricted to records with trustworthy labels: injected errors and clean negatives. Two smaller details matter for this data:

- **Hiding future years.** With probability 0.3, a training step drops every temporal edge that crosses a random year, as if the data ended there. The newest year in real use has no `next` edge, and the model has to work there too.
- **Checkpointing on mean per-type AUPRC.** We keep the step with the best validation score. If that score pools all types, it mostly tracks the most common type. In the full project, state-wide zeros were 60% of positives and pooled validation sat near 0.96 the whole time, so it could not pick a good step.

The bigger choice is **which injected errors the model trains on.** The usual recipe injects errors once and trains on that fixed copy. With synthetic labels we do not have to. We can draw *fresh* errors: several independently injected copies of the training districts, cycled one per step. The real graph stays fixed. Only which nodes are corrupted, and how, changes.

```python
# Core of GNNDetector.fit: `copies` holds 8 independently injected versions of the training districts.
val_frame, val_labels = val
sets = []
for frame, labels in copies:
    g = self.graph(frame, fit=True)
    mask = torch.as_tensor(eval_mask(labels))    # injected errors and clean negatives only
    y = torch.as_tensor(labels.is_error.to_numpy(), dtype=torch.float)
    sets.append((g, mask, y))

for step in range(self.steps):
    g, mask, y = sets[step % len(sets)]          # a different injected copy each step
    self.net.train()
    if rng.random() < self.hide_prob:            # 0.3: pretend the data ends at a random year
        edges = hide_across_cutoff(g, rng)
    else:
        edges = {k: g[k].edge_index for k in g.edge_types}
    logits = self.net({t: g[t].x for t in g.node_types}, edges)
    loss = nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if (step + 1) % EVAL_EVERY == 0:              # checkpoint on mean AUPRC over error types
        val_macro = macro_auprc(self.score(val_frame), val_labels)
        if val_macro > best:
            best, best_state = val_macro, copy.deepcopy(self.net.state_dict())
self.net.load_state_dict(best_state)
```

We used 8 copies and up to 800 full-batch steps. This is data augmentation in the same sense as random crops for images, and it is common in synthetic anomaly detection. In self-supervised anomaly detection such as CutPaste (Li et al., 2021), a new synthetic anomaly is generated for every batch. The next section shows why it mattered so much here.

## Results

### First round: every graph network trailed

Our first benchmark trained each method once on one injected copy. XGBoost on hand-built features scored 0.79 macro AUPRC. The best learned GNNs were the graph transformer at 0.57 and our difference R-GCN at 0.53; GraphSAGE and a plain R-GCN were below 0.45. The difference messages did help where we expected, raising one-year shocks from 0.08 to 0.25, and the spread-aware hubs raised district copies from 0.24 to 0.40. They barely moved the average.

[[fig8_architectures.png|Figure 3. The first-round architecture comparison. Mean AUPRC over six injected error types, including state-wide zeros, one split per type. Every learned graph network trailed both XGBoost models by at least 0.16.]]

This matches GADBench (Tang et al., 2023), where tree ensembles often beat GNNs on graph anomaly detection. But "trees win" is not an explanation. So we ran a set of small experiments to find out why.

### After the fixes: the graph helps, hand-built features help more

The main comparison below averages 6 runs: 3 district splits times 2 seeds. Every model except one trains on the same 8 fresh injected copies.

[[table3_main_results.png|Table 3. Main results, mean of six runs.]]

[[fig3_main_result.png|Figure 4. The main result. Large dots are means over six runs (three district splits by two seeds), small dots are single runs, and bars show the range. Blue models are GNNs; gray models are XGBoost. Fresh errors move the GNN past XGBoost on the same raw inputs, but not past hand-built features.]]

Three things stand out.

1. **The graph carries real information.** On the same 18 raw inputs, the GNN with fresh errors beats XGBoost by about 0.23. Trees cannot recover a school's history or its district's spread from one row; message passing can.
2. **Fresh errors are worth 0.20.** The same network, the same graph, the same number of steps: only the training errors changed. The gain held on every split, between 0.16 and 0.23.
3. **Hand-built features still win.** Adding them to the GNN brings it to 0.77, a tie with XGBoost on graph summaries. XGBoost on the hand-built features alone leads by 0.04 to 0.07 on every split.

The per-type view shows where the gaps are. CEP ceilings and near-zero runs are easy for everyone, since a rate near 0 or 1 in a poor school is visible from the row itself. District copies separate the models with a graph from XGBoost on raw features (0.10). One-year shocks and level breaks separate the GNN from the hand-built features, and level breaks stay hard for every model.

[[fig4_per_type.png|Figure 5. Performance on each error type, a breakdown by data subset. Easy types are visible from the row itself. District copies need the graph or graph-like features. Level breaks, which need a school's whole history, stay hard for everyone.]]

## Why the graph trails: a failure analysis

We ran four small experiments, each meant to isolate one possible cause. Unless noted, they use one district split and the same injections.

### 1. Learning curves: the network memorized its training errors

We logged training, validation and test AUPRC every 100 steps for 3,000 steps of the original setup. Training AUPRC reached 1.0 within about 300 steps and stayed there. Per-type validation and test AUPRC stayed between about 0.35 and 0.55 the whole time.

With one injected copy there are only a few hundred corrupted training nodes, and every one sits at a fixed position in a fixed graph. A 2-layer network with 64 channels can learn *which* nodes are corrupted instead of *what a corruption looks like*. More steps cannot fix that, which is why training longer did not help.

The curves also exposed a second problem. Checkpoints were chosen on pooled validation AUPRC, and pooled validation sat flat near 0.96 because easy state-wide zeros were 60% of validation positives. The selection signal was blind to the types that mattered.

[[fig5_memorization.png|Figure 6. Memorization, seen in the learning curves of the difference R-GCN trained on one injected copy. Training AUPRC saturates almost at once. Pooled validation, which chose the checkpoint, stays flat near 0.96 because easy state-wide zeros dominate it, while the per-type scores that matter stay near 0.5.]]

### 2. Features, learner, or graph?

To separate three explanations, we trained cells that differ in one factor at a time, all on one injected copy:

[[table4_decomposition.png|Table 4. Separating features, learner and graph, one district split.]]

Read it in pairs. **Features** matter most: hand-built features lift every learner. **Learner** matters next: on identical hand-built inputs, trees beat an MLP by 0.10, the familiar result that tree ensembles beat neural nets on tabular data (Grinsztajn et al., 2022). And in this regime the **graph** added nothing: the GNN on raw features tied XGBoost on raw features, and the GNN with hand features did worse than an MLP with the same features and no graph.

### 3. Ablations: one fix at a time

We then changed one thing at a time from the baseline GNN:

- **Checkpoint on per-type AUPRC** instead of pooled: 0.43 to 0.45.
- **Type-balanced loss**, so each type's positives carry equal weight: 0.52.
- **Series edges** linking every pair of a school's years, so one layer sees its whole history: 0.51.
- **Drop lockstep edges**, which are dense and uninformative in CEP districts where every school reports 100%: 0.52.
- **Fresh injected errors**: 0.70.
- **All of the above together**: 0.65.

Only fresh errors moved the needle much, and it moved every type: district copies from 0.43 to 0.91, one-year shocks from 0.29 to 0.54, CEP ceilings from 0.57 to 0.95.

Is that just more data? A control says no. Giving the trees the same 8 fresh copies did nothing for XGBoost on raw features (0.48 to 0.46) and helped XGBoost on hand-built features less (0.74 to 0.80). Fresh errors fix a problem specific to a high-capacity model that can memorize node identities.

[[fig6_fixes.png|Figure 7. Ablation study, one change at a time from the baseline GNN, on one district split. Only fresh injected errors close most of the gap to XGBoost on hand-built features (dashed line).]]

### 4. A linear probe: what did message passing compute?

If message passing works as intended, the school embedding should encode the comparisons an expert would build by hand. We fit a ridge regression from each school's final embedding to each hand-built feature, on training schools, and measured R² on test schools. The floor is the same regression from the 18 raw inputs. A target the embedding predicts no better than the raw inputs is one the network did not compute from its neighbors.

The GNN did learn several comparisons that no single row contains: the gap from last year (R² 0.32 against −0.04 from raw inputs), the gap from adjacent years (0.39 against −0.01), the spread of the district's rates (0.25 against −0.24), and the share of the district tied with the school (0.35 against 0.02). This is message passing doing its job.

Two targets it did not learn point straight at the remaining gap:

- **The size of the largest break in a school's history** stayed far below zero. With adjacent-year edges and two layers, a school sees at most two years in each direction. A level break needs the whole series. That is why level breaks stay the hardest type.
- **The gap from the district without the school** was no better than the raw inputs (0.55 against 0.54). The hub node's aggregate includes the school being judged, so a school that copies its district pulls the hub toward itself. The hand-built version excludes the record, which is exactly the leave-one-out principle the GNN lacks.

[[fig7_probe.png|Figure 8. An explainability probe. Each row is a hand-built feature; dots show how well a linear read-out recovers it from the raw node inputs (gray) and from the trained GNN's embeddings (blue). The gaps where blue does not move, the leave-one-out district gap and the largest break in a school's history, match the GNN's weakest error types.]]

### Mechanisms, summarized

[[table5_mechanisms.png|Table 5. The mechanisms behind the gap, the evidence for each, and whether it is fixed.]]

## Takeaways

**A negative result can still be informative.** Our GNN did not beat the best baseline. But the analysis shows the graph is not useless: on equal inputs it adds about 0.23 macro AUPRC, and a probe shows it computes history and district comparisons that no single row contains. The gap to hand-built XGBoost has specific, nameable causes.

**With synthetic labels, train on fresh errors.** If your positives are injected, inject new ones during training. For our GNN this was worth more than every architectural change combined. Without it, a GNN learns node identities, and no amount of training fixes that.

**Check your checkpoint signal.** A pooled validation metric dominated by one easy class can stay flat at 0.96 while the classes you care about sit near 0.5.

**Leave-one-out is an inductive bias GNNs lack by default.** Hand-built anomaly features compare a record with its context *excluding itself*. A hub node that aggregates its members includes the very node being judged, and a shared error pulls the context toward itself. A message-passing scheme that masks the receiving node from its own hub aggregate is a natural next step.

**Match the receptive field to the error.** A level break is a property of a whole series. Two hops along adjacent-year edges see five years at most. Series edges were the right idea, though they did not help on their own under the old objective; they deserve a retest with fresh errors.

**What we would try next:**

1. Leave-one-out hub messages, where a district's message to a school excludes that school's own contribution.
2. Series edges and direct state-to-school edges, retested with fresh errors.
3. A plain neural net with the hand-built features and fresh errors, to measure exactly what the graph adds once those features are in.
4. Checking the top-ranked records against hand-coded real errors, since every number here is on synthetic errors.

**Caveats.** All numbers are on injected errors in a four-state sample. The main comparison covers three district splits and two seeds; the ablations and the probe use one split. Graph methods in the first round were not all trained for the same number of steps.

## Code and Colab

The companion Colab is a self-contained re-implementation of the pipeline in one documented PyTorch Geometric notebook of about 950 lines, with an explanation before each step. It loads the 35,288-row sample, injects the five error types, builds the `HeteroData` graph, defines `DiffConv`, `HubConv` and the difference R-GCN, trains with fresh errors, compares against both XGBoost baselines, and reproduces the learning-curve and probe analyses. It runs in about 20 minutes on a Colab CPU, or about 7 with `QUICK = True`.

- Colab notebook: [Open in Colab](https://colab.research.google.com/github/jordanabb/frl-graph-anomaly/blob/main/colab/frl_graph_errors.ipynb)
- Code: [github.com/jordanabb/frl-graph-anomaly](https://github.com/jordanabb/frl-graph-anomaly). Data sample: `frl_dev_sample.parquet` (670 KB), public CCD and SAIPE data
- Medium: **@jbabbott**

The notebook runs one split and one seed, so its numbers differ a little from the six-run averages above. The ordering is the same: XGBoost on raw features 0.49, the GNN on one copy 0.49, the GNN with fresh errors 0.64, the GNN with hand features 0.79, and XGBoost on hand-built features 0.81. Its learning curves show the memorization effect directly:

[[fig9_colab_curves.png|Figure 9. Output from the Colab. Left: trained on one injected copy, the GNN's training score saturates and validation stalls. Right: with fresh errors each step, the two curves stay close and validation keeps improving. The dotted line marks the kept checkpoint.]]

## References

- Beutel, A., et al. (2013). CopyCatch: Stopping group attacks by spotting lockstep behavior in social networks. WWW.
- Census Bureau. Small Area Income and Poverty Estimates (SAIPE).
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD.
- Corso, G., et al. (2020). Principal neighbourhood aggregation for graph nets. NeurIPS.
- Fey, M., & Lenssen, J. E. (2019). Fast graph representation learning with PyTorch Geometric. ICLR Workshop.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on tabular data? NeurIPS Datasets and Benchmarks.
- Hamilton, W., Ying, R., & Leskovec, J. (2017). Inductive representation learning on large graphs. NeurIPS.
- Hu, Z., et al. (2020). Heterogeneous graph transformer. WWW.
- Li, C.-L., et al. (2021). CutPaste: Self-supervised learning for anomaly detection and localization. CVPR.
- National Center for Education Statistics. Common Core of Data (CCD).
- Owens, A., Reardon, S. F., & Jencks, C. (2016). Income segregation between schools and school districts. American Educational Research Journal.
- Schlichtkrull, M., et al. (2018). Modeling relational data with graph convolutional networks. ESWC.
- Tang, J., et al. (2022). Rethinking graph neural networks for anomaly detection. ICML.
- Tang, J., et al. (2023). GADBench: Revisiting and benchmarking supervised graph anomaly detection. NeurIPS Datasets and Benchmarks.
