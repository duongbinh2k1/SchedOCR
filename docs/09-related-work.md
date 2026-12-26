# 9. Related work

What others have done about the problems of `01-scope.md` §1.1, and what is left for this project. Papers were read for the points made here, not in full; §9.9 says which were read only in part. No search is complete: "not found" below means not found, not that it does not exist.

## 9.1. The question

A document page goes through five models. How much work it needs is known only once layout has run, each input needs a different amount of memory, and the client wants the document by a deadline. Existing work covers parts of this: serving with deadlines, fitting several models in one GPU's memory, and serving pipelines of models.

## 9.2. Serving with deadlines

**Clockwork** [1] starts from the observation that a DNN inference takes almost the same time every run. One central controller can then predict when each action ends, choose the model and batch size, and refuse a request that would be late. SchedOCR shares its shape, one planner that makes every decision for its workers, but not its main tool: SchedOCR does not predict run times, so it never knows in advance that a document will be late (`03-design.md` §3.3). Its measured costs are load times and memory.

**Nexus** [2] chooses batch sizes together with the placement of models on GPUs, and drops early the requests that would spoil a batch. **Symphony** [3] delays a batch while its deadlines allow, to make it larger. **Clipper** [4] finds the batch size by trial: it grows by a fixed step, and shrinks when the latency target is exceeded. SchedOCR's cap after an out-of-memory error moves in a similar way, with memory in the place of latency.

In all four, the question is how large a batch the *deadline* allows. Memory is at most a side condition: Clockwork sets aside a fixed 512 MB for intermediate results, since it runs one model at a time (§5.2 of [1]), and Nexus checks that models fit in memory together when it places them on one GPU. In document parsing under a small budget, *memory* can be the first limit: a single large page may not fit.

## 9.3. Several models in one GPU's memory

Clockwork keeps model weights in GPU pages and evicts the least recently used model (§5.3 of [1]). **Torpor** [5] keeps models in host memory and moves them to the GPU on demand.

**RT-Swap** [6] is the closest work found. It orders jobs by earliest deadline first (EDF) and, when memory runs out, swaps out the task whose next job is released last (§V of [6]). SchedOCR's planner combines the same two principles: EDF, and *lookahead*, which evicts the model needed furthest in the future (the rule Belady showed optimal for page replacement when the future is known [7]). **Neither, nor their combination, is new here.** The setting differs in three ways:

- *What fills the memory.* RT-Swap serves models that together do not fit on the GPU. Here the weights of all five models take 1.1 GiB and fit in every budget of E1. What overflows is the memory of a batch while it runs, and a model is evicted only to make room for that: never at 8 GiB, 8 times in the E1 run at 4 GiB, 37 times at 3 GiB (`04-experiments.md` §4.6).
- *What is known of the future.* RT-Swap's tasks are periodic, with known worst-case times and memory. In SchedOCR a document can arrive at any time, and the next use of a model is known only from tasks already waiting, one stage ahead.
- *Batches.* RT-Swap runs one inference per job and does not discuss batching. Here the planner also chooses how many inputs to run together.

These differences may explain why lookahead brings no gain in this project: evictions are rare at 4 GiB, and at 3 GiB, where they are not, the view of the future is short and the reloads are of small models. This is an interpretation; no experiment isolates it.

**EdgeServing** [8] schedules several models on one edge GPU under deadlines. Its batch size follows the queue length; the part read does not treat memory limits.

## 9.4. Pipelines of models

Nexus also serves queries whose models feed each other, and splits a query's deadline over its models using the average number of calls each stage makes to the next (§4.2 and §6.2 of [2]). **InferLine** [9] chooses hardware, batch size and number of replicas for every stage, by simulating a sample of the traffic against the latency target; each model is visited with a measured probability (its *scale factor*), and a second controller adds replicas when traffic grows.

Both provision a cluster for a stream of many requests whose average behaviour is stable. SchedOCR works at the other end: a fixed GPU and a few documents at a time, of one page or of forty, where one page has no formula and the next thirty. It does not split the deadline: every task inherits its document's, and tasks join the queues as they are discovered. This is simpler, and gives no guarantee.

## 9.5. Several workers on one GPU

**Gpulet** [10] divides a GPU into parts that run models side by side, because one model with small batches does not fill it, and predicts how much neighbours slow each other down. This is the idea behind E3: two workers of 4 GiB against one of 8 GiB. SchedOCR divides only the memory. Its workers are ordinary processes that compete for the GPU's compute, with no partition and no model of their interference. The gain measured is accordingly modest (6 % more pages per second, no clear change in documents on time).

## 9.6. Running out of memory

**vLLM** [11] treats a memory shortage as a normal event for language models: when the cache of the running sequences no longer fits, it stops some, and later restores or recomputes them. SchedOCR takes the same attitude for a different kind of memory, the activations of a batch, which cannot be cut in the middle: the batch is lost and tried again, smaller. DNNMem [12] estimates memory from a model's computation graph instead. SchedOCR profiles each model, and accepts that an estimate for an unusual page can be wrong.

Halving a batch after a failure is common practice. What SchedOCR adds is keeping the lesson per input: the input that failed is run alone, with more room each time, and its document fails only if it does not fit an empty worker or keeps failing. No paper was found that does this inside a deadline scheduler and measures its effect.

## 9.7. Document parsing in practice

PaddleOCR 3.0 [13] offers two servers for its pipelines: a light one, and one built on Triton that can run several instances. According to the PP-StructureV3 documentation [14], a service handles one request at a time, and more concurrency means more instances. **PaddleOCR-VL-1.8** [15] decouples layout from recognition with bounded queues, so that regions of several pages share a batch, as SchedOCR does across documents. It replaces the specialised recognisers with one vision-language model, which is out of this project's scope (`01-scope.md` §1.5). The parts read of [14] and [15] mention no deadline per document. OmniDocBench [16] supplies the pages used here; it measures parsing quality, not serving.

## 9.8. Where this project stands

The ingredients exist: EDF, eviction by next use, batches sized from measurements, retrying after a failure, several workers on one GPU. The contributions of `01-scope.md` §1.4 are therefore to be read as engineering and measurement, not as new algorithms:

- **C1, C2:** these ingredients put together for a case where they meet: the work appears during execution, and memory is needed per input, so weights and activations share one budget.
- **C3:** the same planner driving several workers, each within a memory budget of its own.
- **C4:** models, runtimes and workflows added as plug-ins; no work read makes this its point, and a swapped model has not been shown yet.
- **C5:** each mechanism switched off in turn on a real pipeline, with the results that go against the design kept.

What the measurements say (`04-experiments.md` §4.8), on one trace per experiment but for E1, whose comparison at 8 and 4 GiB was made on three:

- Deadline order carries most of the gain, together with the preference for a loaded model that is switched off with it. Without memory-aware batching fewer documents are on time at both budgets, but that cell mixes two effects. Recovery from out-of-memory errors is what keeps documents from failing at 3 GiB; at 8 GiB and above it is not needed. Lookahead brings nothing.
- Against the simple baseline, the planner finishes more documents on time from 6 GiB up: at 8 GiB on all three traces, by more than noise on two of them; at 12 and 6 GiB on the one trace run there, not significantly. The claim fails at 4 and 3 GiB as it was stated, though the planner is ahead at 4 GiB on all three traces as well. Two workers give more throughput than one, and no clear change in documents on time.

What it does not do, and the works above do: guarantee deadlines (RT-Swap), refuse work that would be late (Clockwork), control interference between workers (Gpulet), or scale to a cluster (Nexus, InferLine).

## 9.9. References

Read in the sections cited: 1, 2, 6, 9, 13. Read in part or through a summary of the text: 5, 8, 14, 15. Abstract or excerpts only: 3, 4, 10, 11, 12, 16. Known result, not read again: 7.

1. A. Gujarati et al. *Serving DNNs like Clockwork: Performance Predictability from the Bottom Up*. OSDI 2020. [arXiv:2006.02464](https://arxiv.org/abs/2006.02464)
2. H. Shen et al. *Nexus: A GPU Cluster Engine for Accelerating DNN-Based Video Analysis*. SOSP 2019. [PDF](https://homes.cs.washington.edu/~arvind/papers/nexus.pdf)
3. L. Chen et al. *Symphony: Optimized DNN Model Serving using Deferred Batch Scheduling*. 2023. [arXiv:2308.07470](https://arxiv.org/abs/2308.07470)
4. D. Crankshaw et al. *Clipper: A Low-Latency Online Prediction Serving System*. NSDI 2017. [arXiv:1612.03079](https://arxiv.org/abs/1612.03079)
5. M. Yu et al. *Torpor: GPU-Enabled Serverless Computing for Low-Latency, Resource-Efficient Inference* (first version: *FaaSwap*). 2023. [arXiv:2306.03622](https://arxiv.org/abs/2306.03622)
6. W. Kang et al. *RT-Swap: Addressing GPU Memory Bottlenecks for Real-Time Multi-DNN Inference*. RTAS 2024. [doi:10.1109/RTAS61025.2024.00037](https://doi.org/10.1109/RTAS61025.2024.00037)
7. L. A. Belady. *A study of replacement algorithms for a virtual-storage computer*. IBM Systems Journal, 1966.
8. J. Cao et al. *EdgeServing: Deadline-Aware Multi-DNN Serving at the Edge*. 2026. [arXiv:2605.05527](https://arxiv.org/abs/2605.05527)
9. D. Crankshaw et al. *InferLine: Latency-Aware Provisioning and Scaling for Prediction Serving Pipelines*. SoCC 2020. [arXiv:1812.01776](https://arxiv.org/abs/1812.01776)
10. S. Choi et al. *Serving Heterogeneous Machine Learning Models on Multi-GPU Servers with Spatio-Temporal Sharing*. USENIX ATC 2022. [Page](https://www.usenix.org/conference/atc22/presentation/choi-seungbeom), [arXiv:2109.01611](https://arxiv.org/abs/2109.01611)
11. W. Kwon et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
12. Y. Gao et al. *Estimating GPU Memory Consumption of Deep Learning Models*. ESEC/FSE 2020 (industry track). [Page](https://www.microsoft.com/en-us/research/publication/estimating-gpu-memory-consumption-of-deep-learning-models/)
13. C. Cui et al. *PaddleOCR 3.0 Technical Report*. 2025. [arXiv:2507.05595](https://arxiv.org/abs/2507.05595)
14. PaddleOCR documentation, [PP-StructureV3](https://paddlepaddle.github.io/PaddleOCR/main/en/version3.x/algorithm/PP-StructureV3/PP-StructureV3.html)
15. *PaddleOCR-VL-1.8: Higher Accuracy, Faster Inference and Broader Language Coverage for Document Parsing*. 2026. [arXiv:2612.04209](https://arxiv.org/abs/2612.04209)
16. L. Ouyang et al. *OmniDocBench: Benchmarking Diverse PDF Document Parsing with Comprehensive Annotations*. CVPR 2025. [arXiv:2412.07626](https://arxiv.org/abs/2412.07626)
