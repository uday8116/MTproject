# Phase 5: Worked examples

Four real validation patients, picked by a fixed rule (the first patient in `results/phase4_val_ranks.csv` that fits each description), not because they look good. Each patient's own paper is hidden from the knowledge base. Scores are the LightGBM re-ranker's scores; the explanation numbers add up exactly to the score.

## A. correct disease ranked 1st

Patient `PMID_30622101_patient` (paper PMID:30622101). Correct diagnosis: **Xia-Gibbs syndrome** (OMIM:615829). Rank of the correct disease in Phase 4: 1. Explained in 10.1 s.

```text
The patient has 18 recorded symptoms and 9 symptoms checked and absent.
  - Wide mouth (HP:0000154)
  - Macrocephaly (HP:0000256)
  - Broad forehead (HP:0000337)
  - Aggressive behavior (HP:0000718)
  - Anxiety (HP:0000739)
  - Delayed speech and language development (HP:0000750)
  - Soft skin (HP:0000977)
  - Global developmental delay (HP:0001263)
  - Motor delay (HP:0001270)
  - Short foot (HP:0001773)
  - Cerebral atrophy (HP:0002059)
  - Gait ataxia (HP:0002066)
  - Bilateral tonic-clonic seizure (HP:0002069)
  - Scoliosis (HP:0002650)
  - Short stature (HP:0004322)
  - Severe intellectual disability (HP:0010864)
  - Narrow palpebral fissure (HP:0045025)
  - Self-injurious behavior (HP:0100716)

1. Xia-Gibbs syndrome (OMIM:615829)   model score 2.71   <-- the correct diagnosis
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Short foot  (+0.81): the disease lists this same symptom (reported in 4 of 6 patients)
     + Soft skin  (+0.77): the disease lists this same symptom (reported in 3 of 7 patients)
     + Gait ataxia  (+0.77): the disease lists this same symptom (reported in 5 of 13 patients)
     + Scoliosis  (+0.67): the disease lists this same symptom (reported in 16 of 39 patients)
     + Broad forehead  (+0.64): the disease lists this same symptom (reported in 21 of 35 patients)
   Symptoms that pull the score down:
     - Wide mouth  (-0.43): it shares the parent symptom "Abnormality of mouth size" with the disease symptom "Narrow mouth" (reported in 1 of 11 patients)
     - Bilateral tonic-clonic seizure  (-0.39): the disease lists the more specific symptom "Bilateral tonic-clonic seizure with focal onset" (reported in 1 of 1 patient)
     - Narrow palpebral fissure  (-0.37): it shares the parent symptom "Abnormal size of the palpebral fissures" with the disease symptom "Long palpebral fissure" (reported in 1 of 11 patients)
   Expected symptoms that are missing (most useful first):
     * Narrow nail: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.77
     * Bicoronal synostosis: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.76
     * Impaired toileting ability: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.75
     * Abnormality of the cochlear nerve: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.74
     * Frontal cortical atrophy: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.70

2. ReNU syndrome (OMIM:620851)   model score 0.92
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Cerebral atrophy  (+0.90): the disease lists this same symptom (reported in 1 of 1 patient)
     + Self-injurious behavior  (+0.60): the disease lists this same symptom (reported in 1 of 1 patient)
     + Narrow palpebral fissure  (+0.59): the disease lists this same symptom (reported in 1 of 49 patients)
     + Delayed speech and language development  (+0.57): the disease lists this same symptom (reported in 9 of 9 patients)
     + Anxiety  (+0.55): the disease lists this same symptom (reported in 2 of 2 patients)
   Symptoms that pull the score down:
     - Broad forehead  (-0.39): it shares the parent symptom "Abnormal forehead morphology" with the disease symptom "Narrow forehead" (reported in 5 of 60 patients)
     - Soft skin  (-0.26): it shares the parent symptom "Abnormal skin morphology" with the disease symptom "Single transverse palmar crease" (reported in 11 of 61 patients)
     - Short foot  (-0.25): it shares the parent symptom "Aplasia/hypoplasia involving the skeleton" with the disease symptom "Short sternum" (reported in 6 of 50 patients)
     - Macrocephaly  (-0.24): it shares the parent symptom "Abnormality of skull size" with the disease symptom "Microcephaly" (reported in 9 of 9 patients)
     - Bilateral tonic-clonic seizure  (-0.22): the disease lists the broader symptom "Seizure" (reported in 45 of 60 patients)
   Symptoms this disease does not explain:
     ? Soft skin: it shares the parent symptom "Abnormal skin morphology" with the disease symptom "Single transverse palmar crease" (reported in 11 of 61 patients)
     ? Bilateral tonic-clonic seizure: the disease lists the broader symptom "Seizure" (reported in 45 of 60 patients)
     ? Short foot: it shares the parent symptom "Aplasia/hypoplasia involving the skeleton" with the disease symptom "Short sternum" (reported in 6 of 50 patients)
   Expected symptoms that are missing (most useful first):
     * Impaired toileting ability: reported in 10 of 11 patients; not recorded; adding it would change the score by +1.97
     * Central apnea: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.43
     * Sensory seeking: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.40
     * Gray matter heterotopia: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.00
     * Progressive microcephaly: reported in 10 of 11 patients; not recorded; adding it would change the score by +0.92

3. Stolerman neurodevelopmental syndrome (OMIM:618505)   model score -0.33
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Soft skin  (+0.70): the disease lists this same symptom (reported in 1 of 1 patient)
     + Short foot  (+0.55): the disease lists this same symptom (reported in 2 of 2 patients)
     + Wide mouth  (+0.48): the disease lists this same symptom (reported in 5 of 5 patients)
     + Macrocephaly  (+0.42): the disease lists this same symptom (reported in 5 of 5 patients)
     + Self-injurious behavior  (+0.39): the disease lists this same symptom (reported in 1 of 1 patient)
   Symptoms that pull the score down:
     - Narrow palpebral fissure  (-0.72): it shares the parent symptom "Abnormality of the palpebral fissures" with the disease symptom "Downslanted palpebral fissures" (reported in 2 of 2 patients)
     - Gait ataxia  (-0.56): the disease lists the broader symptom "Ataxia" (reported in 1 of 1 patient)
   Symptoms this disease does not explain:
     ? Narrow palpebral fissure: it shares the parent symptom "Abnormality of the palpebral fissures" with the disease symptom "Downslanted palpebral fissures" (reported in 2 of 2 patients)
   Expected symptoms that are missing (most useful first):
     * Interrupted aortic arch type B: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.50
     * Shoulder dystocia: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.50
     * Accommodative esotropia: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.50
     * Obstipation: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.48
     * Sinus venosus atrial septal defect: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.47

4. Intellectual developmental disorder, X-linked syndromic 37 (OMIM:301118)   model score -1.17
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Macrocephaly  (+0.64): the disease lists this same symptom (reported in 2 of 2 patients)
     + Scoliosis  (+0.60): the disease lists this same symptom (reported in 4 of 4 patients)
     + Global developmental delay  (+0.49): the disease lists this same symptom (reported in 1 of 2 patients)
     + Delayed speech and language development  (+0.48): the disease lists this same symptom (reported in 16 of 18 patients)
     + Broad forehead  (+0.47): the disease lists this same symptom (reported in 3 of 18 patients)
   Symptoms that pull the score down:
     - Gait ataxia  (-0.42): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Involuntary movements" (reported in 1 of 18 patients)
     - Self-injurious behavior  (-0.41): it shares the parent symptom "Recurrent maladaptive behavior" with the disease symptom "Attention deficit hyperactivity disorder" (reported in 6 of 18 patients)
     - Soft skin  (-0.35): it shares the parent symptom "Abnormal skin morphology" with the disease symptom "Single transverse palmar crease" (reported in 2 of 18 patients)
     - Narrow palpebral fissure  (-0.32): it shares the parent symptom "Abnormal size of the palpebral fissures" with the disease symptom "Long palpebral fissure" (reported in 3 of 18 patients)
     - Short stature  (-0.26): it shares the parent symptom "Growth delay" with the disease symptom "Delayed puberty" (reported in 2 of 11 patients)
   Symptoms this disease does not explain:
     ? Soft skin: it shares the parent symptom "Abnormal skin morphology" with the disease symptom "Single transverse palmar crease" (reported in 2 of 18 patients)
     ? Gait ataxia: it shares the parent symptom "Abnormal central motor function" with the disease symptom "Involuntary movements" (reported in 1 of 18 patients)
     ? Bilateral tonic-clonic seizure: the disease lists the broader symptom "Seizure" (reported in 1 of 1 patient)
   Expected symptoms that are missing (most useful first):
     * Caesarean section: reported in 9 of 18 patients; not recorded; adding it would change the score by +0.64
     * Myopia: reported in 4 of 4 patients; not recorded; adding it would change the score by +0.34
     * Inguinal hernia: reported in 13 of 18 patients; not recorded; adding it would change the score by +0.29
     * Hypotonia: reported in 13 of 18 patients; not recorded; adding it would change the score by +0.15
     * Thin upper lip vermilion: reported in 12 of 18 patients; not recorded; adding it would change the score by +0.12

5. Developmental and epileptic encephalopathy 119 (OMIM:621304)   model score -1.47
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Wide mouth  (+0.51): the disease lists this same symptom (reported in 7 of 13 patients)
     + Gait ataxia  (+0.50): the disease lists this same symptom (reported in 3 of 3 patients)
     + Aggressive behavior  (+0.50): the disease lists this same symptom (reported in 2 of 6 patients)
     + Bilateral tonic-clonic seizure  (+0.46): the disease lists this same symptom (reported in 8 of 16 patients)
     + Scoliosis  (+0.44): the disease lists the more specific symptom "Kyphoscoliosis" (reported in 2 of 2 patients)
   Symptoms that pull the score down:
     - Soft skin  (-0.49): it shares the parent symptom "Abnormal skin morphology" with the disease symptom "Cutaneous photosensitivity" (reported in 1 of 1 patient)
     - Broad forehead  (-0.37): it shares the parent symptom "Abnormal forehead morphology" with the disease symptom "Frontal bossing" (reported in 1 of 1 patient)
     - Macrocephaly  (-0.32): it shares the parent symptom "Abnormality of skull size" with the disease symptom "Secondary microcephaly" (reported in 4 of 4 patients)
     - Short foot  (-0.22): it shares the parent symptom "Aplasia/hypoplasia involving bones of the extremities" with the disease symptom "Small hand" (reported in 1 of 1 patient)
     - Anxiety  (-0.18): it shares the parent symptom "Abnormal experience of reality" with the disease symptom "Psychosis" (reported in 0 of 7 patients)
   Symptoms this disease does not explain:
     ? Soft skin: it shares the parent symptom "Abnormal skin morphology" with the disease symptom "Cutaneous photosensitivity" (reported in 1 of 1 patient)
   Expected symptoms that are missing (most useful first):
     * Impaired convergence: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.65
     * Isometric tremor: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.62
     * Reduced social smiling: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.56
     * Ventouse delivery: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.55
     * Breath-holding spell: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.55
```

## B. correct disease ranked 2nd to 5th

Patient `PMID_19836009_Family_B_II_2` (paper PMID:19836009). Correct diagnosis: **Weill-Marchesani syndrome 1** (OMIM:277600). Rank of the correct disease in Phase 4: 2. Explained in 0.2 s.

```text
The patient has 6 recorded symptoms and 3 symptoms checked and absent.
  - Shallow anterior chamber (HP:0000594)
  - Brachydactyly (HP:0001156)
  - Joint stiffness (HP:0001387)
  - Short stature (HP:0004322)
  - Ocular hypertension (HP:0007906)
  - High myopia (HP:0011003)

1. Weill-Marchesani syndrome 3 (OMIM:614819)   model score 1.89
   Without any symptoms the score would be -3.93; the symptoms below add up to the difference (values are exact).
   Symptoms that support it:
     + Short stature  (+1.63): the disease lists this same symptom (reported in 10 of 12 patients)
     + Ocular hypertension  (+1.61): the disease lists this same symptom (reported in 2 of 12 patients)
     + Shallow anterior chamber  (+1.00): the disease lists this same symptom (reported in 3 of 12 patients)
     + Joint stiffness  (+0.58): the disease lists this same symptom (reported in 5 of 12 patients)
     + High myopia  (+0.56): the disease lists this same symptom (reported in 3 of 12 patients)

2. Weill-Marchesani syndrome 1 (OMIM:277600)   model score 0.36   <-- the correct diagnosis
   Without any symptoms the score would be -3.93; the symptoms below add up to the difference (values are exact).
   Symptoms that support it:
     + Shallow anterior chamber  (+1.68): the disease lists this same symptom (frequency unknown)
     + Brachydactyly  (+1.09): the disease lists this same symptom (reported in 6 of 6 patients)
     + High myopia  (+1.02): the disease lists this same symptom (reported in 6 of 6 patients)
     + Joint stiffness  (+0.90): the disease lists this same symptom (reported in 6 of 6 patients)
     + Short stature  (+0.70): the disease lists this same symptom (reported in 6 of 6 patients)
   Symptoms that pull the score down:
     - Ocular hypertension  (-1.09): it shares the parent symptom "Abnormal eye physiology" with the disease symptom "High myopia" (reported in 6 of 6 patients)
   Symptoms this disease does not explain:
     ? Ocular hypertension: it shares the parent symptom "Abnormal eye physiology" with the disease symptom "High myopia" (reported in 6 of 6 patients)
   Expected symptoms that are missing (most useful first):
     * Microspherophakia: reported in 6 of 6 patients; not recorded; adding it would change the score by -0.15
     * Glaucoma: reported in 6 of 6 patients; not recorded; adding it would change the score by -0.32
     * Ectopia lentis: reported in 6 of 6 patients; not recorded; adding it would change the score by -0.53

3. Macrophthalmia, colobomatous, with microcornea (OMIM:602499)   model score -0.14
   Without any symptoms the score would be -3.93; the symptoms below add up to the difference (values are exact).
   Symptoms that support it:
     + Shallow anterior chamber  (+3.21): the disease lists this same symptom (reported in 11 of 11 patients)
     + Ocular hypertension  (+1.40): the disease lists this same symptom (described as "very rare")
     + High myopia  (+0.13): the disease lists the broader symptom "Myopia" (reported in 11 of 11 patients)
   Symptoms that pull the score down:
     - Joint stiffness  (-0.32): it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Shallow anterior chamber" (reported in 11 of 11 patients)
     - Brachydactyly  (-0.32): it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Shallow anterior chamber" (reported in 11 of 11 patients)
     - Short stature  (-0.30): it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Shallow anterior chamber" (reported in 11 of 11 patients)
   Symptoms this disease does not explain:
     ? Brachydactyly: it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Shallow anterior chamber" (reported in 11 of 11 patients)
     ? Joint stiffness: it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Shallow anterior chamber" (reported in 11 of 11 patients)
     ? Short stature: it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Shallow anterior chamber" (reported in 11 of 11 patients)
   Expected symptoms that are missing (most useful first):
     * Increased axial length of the globe: reported in 11 of 11 patients; the doctor checked and found it absent
     * Flat cornea: reported in 11 of 11 patients; not recorded; adding it would change the score by +0.87
     * Chorioretinal coloboma: reported in 11 of 11 patients; not recorded; adding it would change the score by +0.56
     * Optic disc coloboma: reported in 9 of 11 patients; not recorded; adding it would change the score by +0.56
     * Microcornea: reported in 11 of 11 patients; not recorded; adding it would change the score by +0.54

4. Weill-Marchesani syndrome 2, dominant (OMIM:608328)   model score -0.14
   Without any symptoms the score would be -3.93; the symptoms below add up to the difference (values are exact).
   Symptoms that support it:
     + Shallow anterior chamber  (+1.82): the disease lists this same symptom (frequency unknown)
     + Brachydactyly  (+0.97): the disease lists this same symptom (frequency unknown)
     + High myopia  (+0.86): the disease lists this same symptom (reported in 11 of 11 patients)
     + Joint stiffness  (+0.82): the disease lists this same symptom (frequency unknown)
     + Short stature  (+0.59): the disease lists this same symptom (reported in 11 of 11 patients)
   Symptoms that pull the score down:
     - Ocular hypertension  (-1.27): it shares the parent symptom "Abnormal eye physiology" with the disease symptom "Astigmatism" (reported in 1 of 1 patient)
   Symptoms this disease does not explain:
     ? Ocular hypertension: it shares the parent symptom "Abnormal eye physiology" with the disease symptom "Astigmatism" (reported in 1 of 1 patient)
   Expected symptoms that are missing (most useful first):
     * Iridodonesis: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.22
     * Depressed glabella: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.17
     * Striae distensae: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.02
     * Lack of skin elasticity: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.00
     * Thickened helices: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.99

5. Facial dysmorphism, lens dislocation, anterior segment abnormalities, and spontaneous filtering blebs (OMIM:601552)   model score -0.35
   Without any symptoms the score would be -3.93; the symptoms below add up to the difference (values are exact).
   Symptoms that support it:
     + Shallow anterior chamber  (+2.82): the disease lists this same symptom (reported in 7 of 8 patients)
     + Ocular hypertension  (+1.32): the disease lists this same symptom (reported in 6 of 12 patients)
     + High myopia  (+0.98): the disease lists this same symptom (reported in 2 of 4 patients)
   Symptoms that pull the score down:
     - Short stature  (-0.76): it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Lens subluxation" (reported in 2 of 2 patients)
     - Joint stiffness  (-0.63): it shares the parent symptom "Abnormal joint physiology" with the disease symptom "Joint hypermobility" (reported in 1 of 2 patients)
     - Brachydactyly  (-0.15): it shares the parent symptom "Short digit" with the disease symptom "Short finger" (reported in 1 of 2 patients)
   Symptoms this disease does not explain:
     ? Short stature: it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Lens subluxation" (reported in 2 of 2 patients)
     ? Joint stiffness: it shares the parent symptom "Abnormal joint physiology" with the disease symptom "Joint hypermobility" (reported in 1 of 2 patients)
   Expected symptoms that are missing (most useful first):
     * Spherophakia: reported in 4 of 4 patients; not recorded; adding it would change the score by +0.91
     * Anterior synechiae of the anterior chamber: reported in 11 of 12 patients; the doctor checked and found it absent
     * Visual impairment: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.76
     * Lens subluxation: reported in 2 of 2 patients; not recorded; adding it would change the score by +0.71
     * Ectopia lentis: reported in 15 of 15 patients; not recorded; adding it would change the score by +0.71
```

## C. correct disease ranked worse than 5th

Patient `PMID_35962790_Family_A_Individual_1_II_1` (paper PMID:35962790). Correct diagnosis: **Arthrogryposis, distal, type 12** (OMIM:620545). Rank of the correct disease in Phase 4: 12330. Explained in 7.2 s.

```text
The patient has 18 recorded symptoms and 8 symptoms checked and absent.
  - Cryptorchidism (HP:0000028)
  - Low-set ears (HP:0000369)
  - Strabismus (HP:0000486)
  - Dental crowding (HP:0000678)
  - Absent distal interphalangeal creases (HP:0001032)
  - Talipes equinovarus (HP:0001762)
  - Achilles tendon contracture (HP:0001771)
  - Scoliosis (HP:0002650)
  - Thoracic kyphosis (HP:0002942)
  - Spinal rigidity (HP:0003306)
  - Clinodactyly of the 5th finger (HP:0004209)
  - Congenital finger flexion contractures (HP:0005879)
  - Knee flexion contracture (HP:0006380)
  - Ankle flexion contracture (HP:0006466)
  - Hand muscle atrophy (HP:0009130)
  - Tapered distal phalanges of finger (HP:0009884)
  - Acroparesthesia (HP:0031006)
  - Hypoesthesia (HP:0033748)

1. Arthrogryposis, distal, type 1A (OMIM:108120)   model score 1.05
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Absent distal interphalangeal creases  (+3.37): the disease lists this same symptom (reported in 11 of 15 patients)
     + Talipes equinovarus  (+1.04): the disease lists this same symptom (reported in 9 of 15 patients)
     + Knee flexion contracture  (+0.45): the disease lists this same symptom (frequency unknown)
     + Cryptorchidism  (+0.39): the disease lists this same symptom (frequency unknown)
     + Low-set ears  (+0.32): the disease lists this same symptom (frequency unknown)
   Symptoms that pull the score down:
     - Hypoesthesia  (-0.20): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (reported in 0 of 15 patients)
     - Acroparesthesia  (-0.19): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (reported in 0 of 15 patients)
     - Spinal rigidity  (-0.17): it shares the parent symptom "Abnormality of the vertebral column" with the disease symptom "Scoliosis" (frequency unknown)
     - Thoracic kyphosis  (-0.15): it shares the parent symptom "Abnormal curvature of the vertebral column" with the disease symptom "Scoliosis" (frequency unknown)
     - Hand muscle atrophy  (-0.14): it shares the parent symptom "Abnormality of the hand" with the disease symptom "Overlapping fingers" (reported in 14 of 15 patients)
   Symptoms this disease does not explain:
     ? Acroparesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (reported in 0 of 15 patients)
     ? Hypoesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (reported in 0 of 15 patients)
     ? Strabismus: it shares the parent symptom "Abnormal eye physiology" with the disease symptom "Ptosis" (frequency unknown)
     ? Dental crowding: it shares the parent symptom "Abnormal oral morphology" with the disease symptom "Narrow mouth" (frequency unknown)
     ? Hand muscle atrophy: it shares the parent symptom "Abnormality of the hand" with the disease symptom "Overlapping fingers" (reported in 14 of 15 patients)
   Expected symptoms that are missing (most useful first):
     * Ulnar deviation of the hand or of fingers of the hand: reported in 8 of 15 patients; not recorded; adding it would change the score by +1.08
     * Overlapping fingers: reported in 14 of 15 patients; not recorded; adding it would change the score by +1.05

2. Contractural arachnodactyly, congenital (OMIM:121050)   model score -0.62
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Congenital finger flexion contractures  (+2.43): the disease lists this same symptom (reported in 1 of 1 patient)
     + Knee flexion contracture  (+0.99): the disease lists this same symptom (reported in 1 of 1 patient)
     + Scoliosis  (+0.64): the disease lists this same symptom (reported in 11 of 15 patients)
     + Talipes equinovarus  (+0.41): the disease lists this same symptom (reported in 29 of 102 patients)
     + Achilles tendon contracture  (+0.24): it shares the parent symptom "Foot joint contracture" with the disease symptom "Camptodactyly of toe" (reported in 2 of 14 patients)
   Symptoms that pull the score down:
     - Dental crowding  (-0.19): it shares the parent symptom "Abnormal oral morphology" with the disease symptom "High palate" (reported in 30 of 102 patients)
     - Spinal rigidity  (-0.18): it shares the parent symptom "Abnormality of the vertebral column" with the disease symptom "Scoliosis" (reported in 11 of 15 patients)
     - Hypoesthesia  (-0.18): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (frequency unknown)
     - Strabismus  (-0.17): it shares the parent symptom "Abnormal eye physiology" with the disease symptom "Myopia" (frequency unknown)
     - Acroparesthesia  (-0.16): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (frequency unknown)
   Symptoms this disease does not explain:
     ? Cryptorchidism: it shares the parent symptom "Phenotypic abnormality" with the disease symptom "Increased upper to lower segment ratio" (reported in 1 of 1 patient)
     ? Acroparesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (frequency unknown)
     ? Hypoesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (frequency unknown)
     ? Strabismus: it shares the parent symptom "Abnormal eye physiology" with the disease symptom "Myopia" (frequency unknown)
     ? Dental crowding: it shares the parent symptom "Abnormal oral morphology" with the disease symptom "High palate" (reported in 30 of 102 patients)
   Expected symptoms that are missing (most useful first):
     * Increased upper to lower segment ratio: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.55
     * Crumpled ear: reported in 90 of 119 patients; not recorded; adding it would change the score by +1.49
     * Patellar subluxation: reported in 12 of 22 patients; not recorded; adding it would change the score by +1.28
     * Elbow flexion contracture: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.27
     * Elbow contracture: reported in 10 of 14 patients; not recorded; adding it would change the score by +1.27

3. Escobar syndrome (OMIM:265000)   model score -1.06
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Knee flexion contracture  (+0.73): the disease lists this same symptom (reported in 3 of 3 patients)
     + Cryptorchidism  (+0.73): the disease lists this same symptom (reported in 5 of 5 patients)
     + Scoliosis  (+0.49): the disease lists this same symptom (reported in 8 of 13 patients)
     + Low-set ears  (+0.48): the disease lists this same symptom (reported in 1 of 3 patients)
     + Talipes equinovarus  (+0.45): the disease lists this same symptom (frequency unknown)
   Symptoms that pull the score down:
     - Hypoesthesia  (-0.22): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Gait disturbance" (reported in 1 of 3 patients)
     - Hand muscle atrophy  (-0.19): it shares the parent symptom "Abnormality of the hand" with the disease symptom "Arachnodactyly" (reported in 10 of 11 patients)
     - Absent distal interphalangeal creases  (-0.17): it shares the parent symptom "Abnormal finger morphology" with the disease symptom "Arachnodactyly" (reported in 10 of 11 patients)
     - Acroparesthesia  (-0.16): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Gait disturbance" (reported in 1 of 3 patients)
     - Tapered distal phalanges of finger  (-0.15): it shares the parent symptom "Abnormal finger morphology" with the disease symptom "Arachnodactyly" (reported in 10 of 11 patients)
   Symptoms this disease does not explain:
     ? Acroparesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Gait disturbance" (reported in 1 of 3 patients)
     ? Hypoesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Gait disturbance" (reported in 1 of 3 patients)
     ? Strabismus: it shares the parent symptom "Abnormal eye physiology" with the disease symptom "Ptosis" (reported in 2 of 2 patients)
     ? Hand muscle atrophy: it shares the parent symptom "Abnormality of the hand" with the disease symptom "Arachnodactyly" (reported in 10 of 11 patients)
     ? Spinal rigidity: it shares the parent symptom "Abnormality of the vertebral column" with the disease symptom "Kyphosis" (reported in 7 of 10 patients)
   Expected symptoms that are missing (most useful first):
     * Down-sloping shoulder: reported in 2 of 3 patients; not recorded; adding it would change the score by +1.58
     * Multiple joint contractures: reported in 2 of 3 patients; not recorded; adding it would change the score by +1.48
     * Pterygium: reported in 11 of 11 patients; not recorded; adding it would change the score by +0.86
     * Decreased fetal movement: reported in 3 of 3 patients; not recorded; adding it would change the score by +0.43
     * Downturned corners of mouth: reported in 2 of 2 patients; not recorded; adding it would change the score by +0.43

4. Robinow syndrome, autosomal recessive (OMIM:268310)   model score -1.39
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Absent distal interphalangeal creases  (+1.17): it shares the parent symptom "Absent phalangeal crease" with the disease symptom "Single interphalangeal crease of fifth finger" (reported in 1 of 2 patients)
     + Dental crowding  (+0.97): the disease lists this same symptom (frequency unknown)
     + Cryptorchidism  (+0.72): the disease lists this same symptom (reported in 5 of 10 patients)
     + Low-set ears  (+0.53): the disease lists this same symptom (reported in 14 of 21 patients)
     + Strabismus  (+0.51): the disease lists this same symptom (reported in 4 of 21 patients)
   Symptoms that pull the score down:
     - Talipes equinovarus  (-0.24): it shares the parent symptom "Abnormal foot morphology" with the disease symptom "Bifid distal phalanx of toe" (frequency unknown)
     - Hypoesthesia  (-0.24): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (frequency unknown)
     - Knee flexion contracture  (-0.23): it shares the parent symptom "Abnormality of lower limb joint" with the disease symptom "Hip dislocation" (reported in 3 of 19 patients)
     - Acroparesthesia  (-0.20): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (frequency unknown)
     - Achilles tendon contracture  (-0.19): it shares the parent symptom "Joint contracture" with the disease symptom "Camptodactyly" (reported in 4 of 21 patients)
   Symptoms this disease does not explain:
     ? Acroparesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (frequency unknown)
     ? Hypoesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Intellectual disability" (frequency unknown)
     ? Hand muscle atrophy: it shares the parent symptom "Abnormality of the hand" with the disease symptom "Proximal fifth finger symphalangism" (reported in 2 of 2 patients)
     ? Talipes equinovarus: it shares the parent symptom "Abnormal foot morphology" with the disease symptom "Bifid distal phalanx of toe" (frequency unknown)
     ? Spinal rigidity: it shares the parent symptom "Abnormality of the vertebral column" with the disease symptom "Hemivertebrae" (reported in 21 of 24 patients)
   Expected symptoms that are missing (most useful first):
     * Proximal fifth finger symphalangism: reported in 2 of 2 patients; not recorded; adding it would change the score by +1.77
     * Mesomelia: reported in 22 of 22 patients; not recorded; adding it would change the score by +1.20
     * Small nail: reported in 2 of 2 patients; not recorded; adding it would change the score by +0.87
     * Midface retrusion: reported in 21 of 22 patients; not recorded; adding it would change the score by +0.81
     * Brachydactyly: reported in 24 of 24 patients; not recorded; adding it would change the score by +0.77

5. Arthrogryposis, distal, type 2A (Freeman-Sheldon) (OMIM:193700)   model score -1.44
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Dental crowding  (+1.04): the disease lists this same symptom (reported in 14 of 14 patients)
     + Low-set ears  (+0.58): the disease lists this same symptom (reported in 1 of 1 patient)
     + Talipes equinovarus  (+0.55): the disease lists this same symptom (reported in 2 of 2 patients)
     + Strabismus  (+0.54): the disease lists this same symptom (reported in 12 of 27 patients)
     + Cryptorchidism  (+0.53): the disease lists this same symptom (reported in 5 of 12 patients)
   Symptoms that pull the score down:
     - Tapered distal phalanges of finger  (-0.32): it shares the parent symptom "Abnormal finger morphology" with the disease symptom "Flexion contracture of finger" (reported in 28 of 28 patients)
     - Hypoesthesia  (-0.29): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (reported in 28 of 28 patients)
     - Acroparesthesia  (-0.28): it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (reported in 28 of 28 patients)
     - Hand muscle atrophy  (-0.28): it shares the parent symptom "Abnormality of the hand" with the disease symptom "Flexion contracture of finger" (reported in 28 of 28 patients)
     - Absent distal interphalangeal creases  (-0.27): it shares the parent symptom "Abnormal finger morphology" with the disease symptom "Flexion contracture of finger" (reported in 28 of 28 patients)
   Symptoms this disease does not explain:
     ? Acroparesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (reported in 28 of 28 patients)
     ? Hypoesthesia: it shares the parent symptom "Abnormal nervous system physiology" with the disease symptom "Motor delay" (reported in 28 of 28 patients)
     ? Hand muscle atrophy: it shares the parent symptom "Abnormality of the hand" with the disease symptom "Flexion contracture of finger" (reported in 28 of 28 patients)
     ? Spinal rigidity: it shares the parent symptom "Abnormality of the vertebral column" with the disease symptom "Short neck" (reported in 1 of 1 patient)
     ? Absent distal interphalangeal creases: it shares the parent symptom "Abnormal finger morphology" with the disease symptom "Flexion contracture of finger" (reported in 28 of 28 patients)
   Expected symptoms that are missing (most useful first):
     * Pursed lips: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.26
     * Chordee: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.77
     * Short nose: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.65
     * Wide nasal bridge: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.62
     * Depressed nasal bridge: reported in 2 of 2 patients; not recorded; adding it would change the score by +0.62
```

## D. 10 or more symptoms, correct disease in the top 5, a different patient from A

Patient `PMID_32256298_Case_Report` (paper PMID:32256298). Correct diagnosis: **Xia-Gibbs syndrome** (OMIM:615829). Rank of the correct disease in Phase 4: 1. Explained in 8.8 s.

```text
The patient has 15 recorded symptoms and 30 symptoms checked and absent.
  - Thin upper lip vermilion (HP:0000219)
  - Broad forehead (HP:0000337)
  - Synophrys (HP:0000664)
  - Aggressive behavior (HP:0000718)
  - Delayed speech and language development (HP:0000750)
  - Intellectual disability (HP:0001249)
  - Seizure (HP:0001250)
  - Ataxia (HP:0001251)
  - Hypotonia (HP:0001252)
  - Global developmental delay (HP:0001263)
  - Myoclonus (HP:0001336)
  - Dysphagia (HP:0002015)
  - Bradykinesia (HP:0002067)
  - Scoliosis (HP:0002650)
  - Sleep apnea (HP:0010535)

1. Xia-Gibbs syndrome (OMIM:615829)   model score 2.72   <-- the correct diagnosis
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Ataxia  (+1.01): the disease lists this same symptom (reported in 14 of 23 patients)
     + Synophrys  (+0.93): the disease lists this same symptom (reported in 3 of 8 patients)
     + Aggressive behavior  (+0.79): the disease lists this same symptom (reported in 7 of 23 patients)
     + Broad forehead  (+0.77): the disease lists this same symptom (reported in 21 of 35 patients)
     + Seizure  (+0.76): the disease lists the more specific symptom "Bilateral tonic-clonic seizure" (reported in 1 of 1 patient)
   Symptoms that pull the score down:
     - Dysphagia  (-0.45): it shares the parent symptom "Abnormality of digestive system physiology" with the disease symptom "Constipation" (reported in 1 of 1 patient)
     - Bradykinesia  (-0.35): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Babinski sign" (reported in 1 of 1 patient)
     - Myoclonus  (-0.19): it shares the parent symptom "Involuntary movements" with the disease symptom "Ankle clonus" (reported in 2 of 2 patients)
   Symptoms this disease does not explain:
     ? Dysphagia: it shares the parent symptom "Abnormality of digestive system physiology" with the disease symptom "Constipation" (reported in 1 of 1 patient)
     ? Bradykinesia: it shares the parent symptom "Abnormal central motor function" with the disease symptom "Babinski sign" (reported in 1 of 1 patient)
   Expected symptoms that are missing (most useful first):
     * Impaired toileting ability: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.96
     * Narrow nail: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.96
     * Abnormality of the cochlear nerve: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.96
     * Frontal cortical atrophy: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.87
     * Bicoronal synostosis: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.85

2. Intellectual developmental disorder, X-linked syndromic 37 (OMIM:301118)   model score 0.09
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Synophrys  (+0.89): the disease lists this same symptom (reported in 6 of 18 patients)
     + Broad forehead  (+0.82): the disease lists this same symptom (reported in 3 of 18 patients)
     + Dysphagia  (+0.68): the disease lists this same symptom (reported in 1 of 18 patients)
     + Aggressive behavior  (+0.57): the disease lists this same symptom (reported in 1 of 18 patients)
     + Thin upper lip vermilion  (+0.57): the disease lists this same symptom (reported in 12 of 18 patients)
   Symptoms that pull the score down:
     - Bradykinesia  (-0.71): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Involuntary movements" (reported in 1 of 18 patients)
     - Myoclonus  (-0.45): the disease lists the broader symptom "Involuntary movements" (reported in 1 of 18 patients)
     - Ataxia  (-0.43): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Involuntary movements" (reported in 1 of 18 patients)
   Symptoms this disease does not explain:
     ? Bradykinesia: it shares the parent symptom "Abnormal central motor function" with the disease symptom "Involuntary movements" (reported in 1 of 18 patients)
   Expected symptoms that are missing (most useful first):
     * Caesarean section: reported in 9 of 18 patients; not recorded; adding it would change the score by +1.20
     * Myopia: reported in 4 of 4 patients; not recorded; adding it would change the score by +1.18
     * Delayed fine motor development: reported in 16 of 18 patients; not recorded; adding it would change the score by +1.14
     * Hypospadias: reported in 8 of 14 patients; not recorded; adding it would change the score by +0.74
     * Inguinal hernia: reported in 13 of 18 patients; not recorded; adding it would change the score by +0.65

3. Intellectual developmental disorder, autosomal dominant 76 (OMIM:621285)   model score 0.05
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Aggressive behavior  (+1.34): the disease lists this same symptom (reported in 1 of 1 patient)
     + Synophrys  (+0.91): the disease lists this same symptom (reported in 1 of 28 patients)
     + Sleep apnea  (+0.70): the disease lists this same symptom (reported in 1 of 2 patients)
     + Broad forehead  (+0.59): the disease lists this same symptom (reported in 1 of 10 patients)
     + Hypotonia  (+0.45): the disease lists this same symptom (reported in 1 of 1 patient)
   Symptoms that pull the score down:
     - Bradykinesia  (-0.27): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Hemiparesis" (reported in 1 of 1 patient)
     - Myoclonus  (-0.24): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Hemiparesis" (reported in 1 of 1 patient)
     - Ataxia  (-0.23): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Hemiparesis" (reported in 1 of 1 patient)
     - Thin upper lip vermilion  (-0.21): it shares the parent symptom "Abnormal upper lip morphology" with the disease symptom "Broad philtrum" (reported in 2 of 13 patients)
     - Dysphagia  (-0.18): it shares the parent symptom "Abnormal esophagus physiology" with the disease symptom "Gastroesophageal reflux" (reported in 1 of 27 patients)
   Symptoms this disease does not explain:
     ? Myoclonus: it shares the parent symptom "Abnormal central motor function" with the disease symptom "Hemiparesis" (reported in 1 of 1 patient)
     ? Bradykinesia: it shares the parent symptom "Abnormal central motor function" with the disease symptom "Hemiparesis" (reported in 1 of 1 patient)
   Expected symptoms that are missing (most useful first):
     * Glanular hypospadias: reported in 1 of 1 patient; not recorded; adding it would change the score by +2.00
     * Generalized joint hypermobility: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.28
     * Hypercalcemia: reported in 1 of 1 patient; not recorded; adding it would change the score by +1.15
     * Relative macrocephaly: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.81
     * Agitation: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.77

4. ReNU syndrome (OMIM:620851)   model score 0.00
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Aggressive behavior  (+0.83): the disease lists this same symptom (reported in 3 of 60 patients)
     + Ataxia  (+0.77): the disease lists this same symptom (reported in 1 of 49 patients)
     + Dysphagia  (+0.73): the disease lists this same symptom (reported in 2 of 49 patients)
     + Seizure  (+0.67): the disease lists this same symptom (reported in 45 of 60 patients)
     + Thin upper lip vermilion  (+0.56): the disease lists this same symptom (reported in 1 of 50 patients)
   Symptoms that pull the score down:
     - Broad forehead  (-0.45): it shares the parent symptom "Abnormal forehead morphology" with the disease symptom "Narrow forehead" (reported in 5 of 60 patients)
     - Sleep apnea  (-0.43): the disease lists the broader symptom "Sleep disturbance" (reported in 5 of 60 patients)
     - Bradykinesia  (-0.33): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Cerebral palsy" (reported in 9 of 50 patients)
     - Synophrys  (-0.18): it shares the parent symptom "Abnormal eyebrow morphology" with the disease symptom "Horizontal eyebrow" (reported in 1 of 20 patients)
     - Myoclonus  (-0.18): it shares the parent symptom "Involuntary movements" with the disease symptom "Clonus" (reported in 3 of 49 patients)
   Symptoms this disease does not explain:
     ? Bradykinesia: it shares the parent symptom "Abnormal central motor function" with the disease symptom "Cerebral palsy" (reported in 9 of 50 patients)
   Expected symptoms that are missing (most useful first):
     * Sensory seeking: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.93
     * Gliosis: reported in 12 of 12 patients; not recorded; adding it would change the score by +0.72
     * Central apnea: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.53
     * Cerebral atrophy: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.33
     * Gray matter heterotopia: reported in 1 of 1 patient; not recorded; adding it would change the score by +0.30

5. Radio-Tartaglia syndrome (OMIM:619312)   model score -0.12
   Without any symptoms the score would be -4.12; the symptoms below add up to the difference (values are sampled from 100 random orders).
   Symptoms that support it:
     + Synophrys  (+0.95): the disease lists this same symptom (reported in 9 of 32 patients)
     + Aggressive behavior  (+0.82): the disease lists this same symptom (reported in 11 of 32 patients)
     + Thin upper lip vermilion  (+0.60): the disease lists this same symptom (reported in 5 of 32 patients)
     + Dysphagia  (+0.56): the disease lists this same symptom (reported in 3 of 32 patients)
     + Ataxia  (+0.56): the disease lists this same symptom (reported in 2 of 32 patients)
   Symptoms that pull the score down:
     - Broad forehead  (-0.61): it shares the parent symptom "Abnormal forehead morphology" with the disease symptom "Narrow forehead" (reported in 6 of 32 patients)
     - Sleep apnea  (-0.57): it shares the parent symptom "Abnormality of mental function" with the disease symptom "Intellectual disability" (reported in 33 of 33 patients)
     - Bradykinesia  (-0.53): it shares the parent symptom "Abnormal central motor function" with the disease symptom "Tremor" (reported in 3 of 32 patients)
     - Myoclonus  (-0.38): it shares the parent symptom "Involuntary movements" with the disease symptom "Tremor" (reported in 3 of 32 patients)
   Symptoms this disease does not explain:
     ? Sleep apnea: it shares the parent symptom "Abnormality of mental function" with the disease symptom "Intellectual disability" (reported in 33 of 33 patients)
     ? Bradykinesia: it shares the parent symptom "Abnormal central motor function" with the disease symptom "Tremor" (reported in 3 of 32 patients)
   Expected symptoms that are missing (most useful first):
     * Gait imbalance: reported in 14 of 27 patients; not recorded; adding it would change the score by +0.46
     * Autistic behavior: reported in 18 of 28 patients; not recorded; adding it would change the score by -0.06
```
