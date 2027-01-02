# 9. Related work

What others have done about the problems of [01-scope](01-scope.md) §1.1, and what is left for this project. Papers were read for the points made here, not in full (§9.9). "Not found" below means that no such work was found, not that none exists.

## 9.1. The question

The work of a page is known only once layout has run, each input needs a different amount of memory, and the client wants the document by a deadline. Existing work covers parts of this: serving with deadlines, fitting several models in one GPU's memory, and serving pipelines of models.

## 9.2. Serving with deadlines

**Clockwork** [1] builds on the observation that a DNN inference takes almost the same time every run. One central controller predicts when each action ends, chooses model and batch size, and refuses a request that would be late. SchedOCR also has one planner that decides for all its workers, but it does not predict run times (03-design §3.3), so it never knows in advance that a document will be late.

**Nexus** [2] chooses batch sizes together with the placement of models on GPUs, and drops early the requests that would spoil a batch. **Symphony** [3] delays a batch while its deadlines allow, to make it larger. **Clipper** [4] grows the batch by a fixed step and shrinks it when the latency target is exceeded; SchedOCR's cap after an out-of-memory error moves in a similar way, for memory instead of latency.

In all four the question is how large a batch the *deadline* allows, and memory is at most a side condition. Clockwork sets aside a fixed 512 MB for intermediate results, since it runs one model at a time (§5.2 of [1]); Nexus checks that models fit in memory together when it places them. In document parsing under a small budget *memory* can be the first limit.

## 9.3. Several models in one GPU's memory

Clockwork keeps model weights in GPU pages and evicts the least recently used model (§5.3 of [1]). **Torpor** [5] keeps models in host memory and moves them to the GPU on demand.

**RT-Swap** [6] is the closest work found. It orders jobs by earliest deadline first (EDF) and, when memory runs out, swaps out the task whose next job is released last (§V of [6]). SchedOCR combines the same two principles: EDF, and *lookahead*, which evicts the model needed furthest in the future (Belady's optimal rule when the future is known [7]). **Neither, nor their combination, is new here.** The setting differs in three ways:

- *What fills the memory.* RT-Swap serves models that together do not fit on the GPU. Here the weights take 1.1 GiB and fit in every budget of E1, and a model is evicted only to make room for a running batch: never at 8 GiB, 8 times in the E1 run at 4 GiB, 37 times at 3 GiB (04-experiments §4.6).
- *What is known of the future.* RT-Swap's tasks are periodic, with known worst-case times and memory. In SchedOCR documents arrive at any time, and the next use of a model is known only from tasks already waiting, one stage ahead.
- *Batches.* RT-Swap runs one inference per job. Here the planner also chooses how many inputs to run together.

This may explain why lookahead brings no gain here: evictions are rare at 4 GiB, and at 3 GiB, where loads and evictions take 9–17 % of a run, the view of the future is short. No experiment isolates this.

**EdgeServing** [8] schedules several models on one edge GPU under deadlines. Its batch size follows the queue length; the part read does not treat memory limits.

## 9.4. Pipelines of models

Nexus also serves queries whose models feed each other, and splits a query's deadline over its models by the average number of calls each stage makes to the next (§4.2 and §6.2 of [2]). **InferLine** [9] chooses hardware, batch size and replicas for every stage by simulating a sample of the traffic against the latency target, and adds replicas when traffic grows.

Both provision a cluster for many requests whose average behaviour is stable. SchedOCR has a fixed GPU and a few documents at a time, whose pages differ widely. It does not split the deadline: every task inherits its document's. This is simpler and gives no guarantee.

## 9.5. Several workers on one GPU

**Gpulet** [10] divides a GPU into parts that run models side by side, because one model with small batches does not fill it, and predicts how much neighbours slow each other down. This is the idea behind E3. SchedOCR divides only the memory: its workers compete for the GPU's compute, without a partition or a model of their interference. The measured gain is modest, 6 % more pages per second and no clear change in documents on time.

## 9.6. Running out of memory

**vLLM** [11] treats a memory shortage as a normal event for language models: when the cache of the running sequences no longer fits, it stops some and later restores or recomputes them. The activations of a batch cannot be cut in the middle, so SchedOCR loses the batch and tries it again, smaller. DNNMem [12] estimates memory from a model's computation graph; SchedOCR profiles each model, and accepts that the estimate for an unusual page can be wrong.

Halving a batch after a failure is common practice. SchedOCR adds a lesson per input: the input that failed is run alone, with more room each time, and its document fails only if the input does not fit an empty worker or keeps failing. No paper was found that does this inside a deadline scheduler and measures its effect.

## 9.7. Document parsing in practice

PaddleOCR 3.0 [13] offers two servers for its pipelines, a light one and one built on Triton that can run several instances. According to the PP-StructureV3 documentation [14], a service handles one request at a time. **PaddleOCR-VL-1.8** [15] decouples layout from recognition with bounded queues, so that regions of several pages share a batch, as SchedOCR does across documents; it replaces the specialised recognisers with one vision-language model, which is out of scope here. The parts read of [14] and [15] mention no deadline per document. OmniDocBench [16] supplies the pages used here; it measures parsing quality, not serving.

## 9.8. Where this project stands

The ingredients exist: EDF, eviction by next use, batches sized from measurements, retrying after a failure, several workers on one GPU. The contributions of 01-scope §1.4 are engineering and measurement, not new algorithms. C1 to C3 put these ingredients together for a case where the work appears during execution and memory is needed per input. C4 adds models, runtimes and workflows as plug-ins, which no work read makes its point; a swapped model has not been shown yet. C5 switches off each mechanism in turn on a real pipeline, and keeps the results that go against the design.

The measurements (04-experiments §4.8) rest on one trace per experiment, except E1 at 8 and 4 GiB, which has three:

- Deadline order carries most of the gain, together with the preference for a loaded model that is switched off with it. Without memory-aware batching fewer documents are on time, but that cell mixes two effects. OOM recovery keeps documents from failing at 3 GiB and is not needed at 8 GiB and above. Lookahead brings nothing.
- Against the simple baseline, the planner has more documents on time from 6 GiB up: at 8 GiB on all three traces, by more than noise on two of them; at 12 and 6 GiB on the one trace run there, not significantly. The claim fails at 4 and 3 GiB as it was stated, though the planner is ahead at 4 GiB on all three traces.
- Two workers give more throughput than one, and no clear change in documents on time.

SchedOCR does not guarantee deadlines (RT-Swap), refuse work that would be late (Clockwork), control interference between workers (Gpulet) or scale to a cluster (Nexus, InferLine).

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
