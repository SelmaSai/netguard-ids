# 📚 Research Papers — NetGuard IDS

## Core IDS Taxonomy & Survey Papers

---

### 1. Hodo et al. (2017) — Primary Reference
**Title:** Shallow and Deep Networks Intrusion Detection System: A Taxonomy and Survey  
**Authors:** E. Hodo, X. Bellekens, A. Hamilton, C. Tachtatzis, R. Atkinson  
**Published:** arXiv:1701.02145v1, 2017  
**URL:** https://arxiv.org/abs/1701.02145  
**Relevance:** This paper provides the foundational IDS taxonomy that NetGuard IDS is directly based on. Covers classification of host-based vs. network-based IDS, anomaly vs. signature detection, and a comprehensive survey of ML techniques from Bayesian Networks to Deep Belief Networks.  
**Key Contributions:**
- First taxonomy to include deep networks alongside shallow networks
- Comparative analysis of ML technique detection rates on KDD99
- Discussion of false positive/negative tradeoffs
- Benchmark: MLP achieves 99.75% DoS detection; DBN achieves 93.49% overall accuracy

---

### 2. Tavallaee et al. (2009) — NSL-KDD Dataset
**Title:** A Detailed Analysis of the KDD CUP 99 Data Set  
**Authors:** M. Tavallaee, E. Bagheri, W. Lu, A.A. Ghorbani  
**Published:** IEEE CISDA 2009  
**URL:** https://doi.org/10.1109/CISDA.2009.5356528  
**Relevance:** Introduces the NSL-KDD dataset which fixes critical problems in the original KDD99 (duplicate records, class imbalance). This is the primary training dataset for NetGuard IDS.  
**Key Contributions:**
- Eliminates ~78% duplicate records from KDD99
- Proportional difficulty sampling across train/test splits
- 41-feature network connection vector definition

---

### 3. Sharafaldin et al. (2018) — CICIDS2017/2018
**Title:** Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization  
**Authors:** I. Sharafaldin, A.H. Lashkari, A.A. Ghorbani  
**Published:** ICISSP 2018  
**URL:** https://doi.org/10.5220/0006639801080116  
**Relevance:** Introduces CICIDS2017, one of the most realistic modern IDS datasets with labeled traffic for Brute Force, DoS, DDoS, Web Attacks, and Infiltration. NetGuard IDS supports this dataset natively.  
**Key Contributions:**
- 80 network traffic features using CICFlowMeter
- Realistic background traffic + attack traffic
- 15 attack categories covering modern threat landscape

---

### 4. LeCun, Bengio & Hinton (2015) — Deep Learning
**Title:** Deep Learning  
**Authors:** Y. LeCun, Y. Bengio, G. Hinton  
**Published:** Nature, Vol. 521, pp. 436–444, 2015  
**URL:** https://doi.org/10.1038/nature14539  
**Relevance:** Foundational paper establishing why deep learning (CNN, RNN) outperforms shallow networks for complex pattern recognition tasks including network traffic classification.  
**Key Contributions:**
- Formal introduction of representation learning
- Backpropagation through deep architectures
- CNNs and RNNs for sequential data
- Establishes basis for deep network IDS approaches

---

### 5. Chen & Guestrin (2016) — XGBoost
**Title:** XGBoost: A Scalable Tree Boosting System  
**Authors:** T. Chen, C. Guestrin  
**Published:** ACM KDD 2016  
**URL:** https://doi.org/10.1145/2939672.2939785  
**Relevance:** XGBoost consistently achieves top-tier accuracy on NSL-KDD and CICIDS datasets. NetGuard IDS uses it as the primary shallow-network classifier.  
**Key Contributions:**
- Regularized gradient boosting framework
- Cache-aware parallel tree construction
- Handles sparse data and missing values natively
- State-of-the-art on tabular ML benchmarks

---

### 6. Kim et al. (2016) — LSTM for IDS
**Title:** Long Short Term Memory Recurrent Neural Network Classifier for Intrusion Detection  
**Authors:** J. Kim, J. Kim, H.L.T. Thu, H. Kim  
**Published:** PlatCon 2016  
**URL:** https://doi.org/10.1109/PlatCon.2016.7456805  
**Relevance:** Directly cited in Hodo et al. LSTM-RNN achieves 96.93% accuracy on KDD99. NetGuard IDS implements an LSTM model based on this architecture.  
**Key Contributions:**
- LSTM addresses vanishing gradient in deep RNNs
- 98.88% detection rate on KDD99
- Temporal dependencies in network traffic modeled effectively

---

### 7. Moustafa & Slay (2015) — UNSW-NB15 Dataset
**Title:** UNSW-NB15: A Comprehensive Data Set for Network Intrusion Detection Systems  
**Authors:** N. Moustafa, J. Slay  
**Published:** MilCIS 2015  
**URL:** https://doi.org/10.1109/MilCIS.2015.7348942  
**Relevance:** UNSW-NB15 is the most modern of the three supported datasets in NetGuard IDS, containing real network traffic from 2015 with 9 contemporary attack categories.  
**Key Contributions:**
- 2,540,044 records with 49 features
- Contemporary attacks: Fuzzers, Analysis, Backdoors, DoS, Exploits, Reconnaissance, Shellcode, Worms
- ARGUS + BRO-IDS feature generation methodology

---

### 8. Alom et al. (2015) — Deep Belief Networks for IDS
**Title:** Intrusion Detection Using Deep Belief Networks  
**Authors:** M.Z. Alom, V. Bontupalli, T.M. Taha  
**Published:** NAECON 2015  
**URL:** https://doi.org/10.1109/NAECON.2015.7443099  
**Relevance:** Demonstrates DBN achieves 97.5% accuracy on NSL-KDD, outperforming both SVM and classic DBN-SVM hybrid. Referenced in Hodo et al.  
**Key Contributions:**
- Greedy layer-by-layer pre-training for IDS
- Superior to SVM on unknown attack types
- Validates deep generative models for anomaly detection

---

### 9. Breiman (2001) — Random Forests
**Title:** Random Forests  
**Authors:** L. Breiman  
**Published:** Machine Learning, Vol. 45, pp. 5–32, 2001  
**URL:** https://doi.org/10.1023/A:1010933404324  
**Relevance:** Random Forest is NetGuard's baseline classifier. It consistently achieves >99% accuracy on NSL-KDD and is computationally efficient for real-time inference.  
**Key Contributions:**
- Ensemble of decorrelated decision trees
- Feature importance for IDS feature selection
- OOB error estimation without holdout set
- Robust to overfitting and noisy features

---

### 10. Chandola, Banerjee & Kumar (2009) — Anomaly Detection Survey
**Title:** Anomaly Detection: A Survey  
**Authors:** V. Chandola, A. Banerjee, V. Kumar  
**Published:** ACM Computing Surveys, Vol. 41, No. 3, 2009  
**URL:** https://doi.org/10.1145/1541880.1541882  
**Relevance:** Comprehensive 72-page survey defining the theoretical foundations for anomaly-based IDS. Critical reading for understanding why certain ML techniques work for network anomaly detection.  
**Key Contributions:**
- Formal taxonomy: point, contextual, collective anomalies
- Classification-based, clustering-based, statistical approaches
- Evaluation challenges in anomaly detection
- Discussion of real-world deployment issues

---

### 11. García-Teodoro et al. (2009) — Anomaly-Based Network IDS
**Title:** Anomaly-based Network Intrusion Detection: Techniques, Systems and Challenges  
**Authors:** P. García-Teodoro, J. Díaz-Verdejo, G. Maciá-Fernández, E. Vázquez  
**Published:** Computers & Security, Vol. 28, pp. 18–28, 2009  
**URL:** https://doi.org/10.1016/j.cose.2008.08.003  
**Relevance:** Directly cited in Hodo et al. Comprehensive analysis of anomaly detection methods including statistical, knowledge-based, and ML approaches specifically for network IDS.  
**Key Contributions:**
- Operational requirements for network IDS deployment
- Attack representation and detection accuracy analysis
- Markov models and statistical profiling for traffic baselining

---

### 12. Hinton et al. (2006) — Deep Belief Networks
**Title:** A Fast Learning Algorithm for Deep Belief Nets  
**Authors:** G.E. Hinton, S. Osindero, Y.W. Teh  
**Published:** Neural Computation, Vol. 18, No. 7, pp. 1527–1554, 2006  
**URL:** https://doi.org/10.1162/neco.2006.18.7.1527  
**Relevance:** Seminal paper that launched modern deep learning. DBN pre-training with RBMs directly applied to IDS in NetGuard's deep detection engine.  
**Key Contributions:**
- Greedy layer-wise unsupervised pre-training
- Restricted Boltzmann Machines as building blocks
- Resolves vanishing gradient in deep networks
- Foundation for all generative deep IDS architectures

---

## Citation Format (BibTeX)

```bibtex
@article{hodo2017shallow,
  title={Shallow and deep networks intrusion detection system: A taxonomy and survey},
  author={Hodo, Elike and Bellekens, Xavier and Hamilton, Andrew and Tachtatzis, Christos and Atkinson, Robert},
  journal={arXiv preprint arXiv:1701.02145},
  year={2017}
}

@inproceedings{tavallaee2009detailed,
  title={A detailed analysis of the KDD CUP 99 data set},
  author={Tavallaee, Mahbod and Bagheri, Ebrahim and Lu, Wei and Ghorbani, Ali A},
  booktitle={IEEE CISDA},
  year={2009}
}

@inproceedings{sharafaldin2018toward,
  title={Toward generating a new intrusion detection dataset and intrusion traffic characterization},
  author={Sharafaldin, Iman and Lashkari, Arash Habibi and Ghorbani, Ali A},
  booktitle={ICISSP},
  year={2018}
}

@article{lecun2015deep,
  title={Deep learning},
  author={LeCun, Yann and Bengio, Yoshua and Hinton, Geoffrey},
  journal={Nature},
  volume={521},
  pages={436--444},
  year={2015}
}

@inproceedings{chen2016xgboost,
  title={XGBoost: A scalable tree boosting system},
  author={Chen, Tianqi and Guestrin, Carlos},
  booktitle={ACM KDD},
  year={2016}
}
```
