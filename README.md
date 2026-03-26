# Analýza výkonu studentů: pandas, lineární regrese a logistická regrese

Tento repozitář řeší dvě části zadání:

1. **analýzu výkonu studentů pomocí pandas a lineární regrese** – tedy predikci konkrétního výsledku `final_score`
2. **klasifikaci projde / neprojde pomocí logistické regrese** – tedy predikci nové proměnné `passed`

Zadání požaduje analýzu špinavých dat, vytvoření modelu a interpretaci výsledků. To odpovídá oběma přiloženým PDF se zadáním. fileciteturn0file1 fileciteturn0file0

---

## Struktura repozitáře

- `dataset.csv` – původní dataset
- `linear_regression_solution.py` – čištění dat, pandas analýza a lineární regrese
- `logistic_regression_solution.py` – čištění dat, vytvoření `passed` a logistická regrese
- `README.md` – vysvětlení postupu a výsledků

---

## 1. Popis čištění dat

Dataset obsahoval několik typů problémů:

- chybějící hodnoty (`NaN`) ve sloupcích `study_hours`, `sleep_hours`, `coffee_cups`
- neplatné textové hodnoty místo čísel, například `?` a `invalid`
- sloupce, které měly být číselné, ale byly načteny jako text
- duplicity jsem kontroloval, ale v datasetu se neobjevily

### Jak jsem data čistil

1. načetl jsem data přes `pandas.read_csv()`
2. odstranil jsem duplicity pomocí `drop_duplicates()`
3. sloupce `study_hours`, `sleep_hours`, `attendance`, `previous_score`, `coffee_cups` a `final_score` jsem převedl na čísla přes `pd.to_numeric(errors="coerce")`
   - neplatné hodnoty se tím změnily na `NaN`
4. chybějící hodnoty ve **vstupních proměnných** jsem nahradil **mediánem** daného sloupce
   - medián je vhodný, protože je odolnější vůči extrémům než průměr
5. řádky s chybějící **cílovou proměnnou `final_score`** jsem odstranil, protože bez skutečného výsledku nelze model učit

### Proč jsem některá data nahradil a jiná smazal

- u vstupních sloupců je rozumné chybějící hodnotu dopočítat, aby dataset neztratil zbytečně mnoho řádků
- u cílového sloupce `final_score` nejde hodnotu spolehlivě doplnit, protože právě tu chceme předpovídat

---

## 2. První analýza dat

Po vyčištění a odstranění řádku bez `final_score` zůstalo pro modelování **11 použitelných řádků**.

- původní dataset: 12 řádků
- řádky odstraněné kvůli chybějícímu `final_score`: 1
- duplicity: 0

### Problematické sloupce

Nejproblematičtější byly:

- `attendance` – obsahovalo `?`
- `previous_score` – obsahovalo `invalid`
- `final_score` – obsahovalo `?`
- `study_hours`, `sleep_hours`, `coffee_cups` – obsahovaly chybějící hodnoty

---

## 3. Vztahy mezi veličinami

Na základě korelací a základního porovnání vychází:

- **previous_score** má nejsilnější vztah k `final_score`
- **attendance** má také velmi silný pozitivní vztah
- **study_hours** mají pozitivní vztah
- **sleep_hours** mají spíše středně pozitivní vztah
- **coffee_cups** mají v tomto datasetu záporný vztah k výsledku

### Korelace s `final_score`

Přibližně vyšly tyto hodnoty:

- `previous_score` ≈ **0.999**
- `attendance` ≈ **0.960**
- `study_hours` ≈ **0.851**
- `sleep_hours` ≈ **0.722**
- `coffee_cups` ≈ **-0.806**

### Odpovědi na otázky ze zadání

#### Co má větší vliv – učení nebo spánek?
V tomto datasetu mají **větší vliv hodiny učení (`study_hours`)** než spánek.

#### Je vztah lineární?
U `study_hours`, `attendance` a `previous_score` vztah vypadá přibližně lineárně. U tak malého datasetu ale nelze dělat příliš silné závěry.

#### Jak docházka ovlivňuje výkon?
Studenti s vyšší docházkou mají zpravidla vyšší `final_score`. Docházka patří mezi nejsilnější faktory.

#### Pomáhá káva výkonu?
V tomto konkrétním datasetu spíše ne. Vyšší počet káv souvisí s horším výsledkem. To ale neznamená, že káva obecně zhoršuje výkon – může jít jen o malý vzorek, kde více kávy pijí unavenější studenti.

---

## 4. Lineární regrese

Lineární regrese řeší úlohu, kde výstupem je **číslo**. V našem případě model předpovídá `final_score`. To odpovídá zadání s predikcí výkonu studenta. fileciteturn0file1

### Vstupy modelu

Použil jsem tyto vstupní proměnné:

- `study_hours`
- `sleep_hours`
- `attendance`
- `previous_score`
- `coffee_cups`

### Výstup modelu

- `final_score`

### Vyhodnocení

Při rozdělení `train_test_split(test_size=0.25, random_state=42)` vyšly přibližně tyto výsledky:

- **MAE ≈ 0.775**
- **RMSE ≈ 0.801**
- **R² ≈ 0.995**

To znamená, že model se na testovacích datech mýlil v průměru asi o **0.78 bodu**.

### Kde dělá chyby?

Na tomto velmi malém datasetu jsou chyby malé. To ale neznamená, že model bude stejně dobrý i na nových datech. U malých datasetů hrozí, že se model „naučí“ příliš konkrétní vzory.

### Co ovlivňuje výkon podle modelu?

Podle analýzy a korelací mají největší vliv hlavně:

1. `previous_score`
2. `attendance`
3. `study_hours`

To dává smysl: student, který měl dobré předchozí výsledky, chodí do školy a věnuje čas učení, má zpravidla lepší výsledek.

---

## 5. Logistická regrese

Logistická regrese nepredikuje přesné číslo, ale **kategorii**. V zadání bylo určeno vytvořit nový sloupec:

```python
passed = final_score >= 75
```

Tím vznikne:

- `1` = student prošel
- `0` = student neprošel

To odpovídá druhému zadání zaměřenému na klasifikaci. fileciteturn0file0

### Proč už nepředpovídáme číslo, ale kategorii?

Protože tentokrát nechceme vědět přesně kolik bodů student získá, ale chceme rozhodnout, zda **projde nebo neprojde**.

### Jak se liší studenti, kteří prošli vs. neprošli?

Po zprůměrování skupin vyšlo přibližně:

#### Neprošli (`passed = 0`)
- `study_hours` ≈ **3.75**
- `sleep_hours` ≈ **6.00**
- `attendance` ≈ **71.25**
- `previous_score` ≈ **62.00**
- `coffee_cups` ≈ **3.50**
- `final_score` ≈ **65.00**

#### Prošli (`passed = 1`)
- `study_hours` ≈ **7.29**
- `sleep_hours` ≈ **7.21**
- `attendance` ≈ **91.14**
- `previous_score` ≈ **84.00**
- `coffee_cups` ≈ **1.86**
- `final_score` ≈ **87.14**

### Hlavní rozdíly mezi skupinami

Studenti, kteří prošli:

- více studovali
- více spali
- měli vyšší docházku
- měli lepší předchozí výsledky
- pili méně kávy

### Vyhodnocení logistické regrese

Při stejném rozdělení dat vyšla:

- **accuracy = 1.000**

To znamená, že model na testovacím vzorku zařadil všechny případy správně. Opět ale platí, že dataset je velmi malý, takže výsledek je potřeba brát opatrně.

### Kde dělá chyby?

V tomto konkrétním test splitu chybu neudělal. V praxi by ale nejspíš chyboval hlavně u hraničních studentů, kteří jsou blízko hranice 75 bodů.

---

## 6. Pravděpodobnost a threshold

Logistická regrese vrací pravděpodobnost pomocí `predict_proba()`.

Například výstup:

```python
[0.20, 0.80]
```

znamená:

- 20 % šance, že student neprojde
- 80 % šance, že student projde

### Co znamená pravděpodobnost 0.8?

Znamená to, že model odhaduje asi **80% pravděpodobnost úspěchu**.

### Jak bys rozhodl hranici (threshold)?

Běžně se používá hranice **0.5**:

- nad 0.5 → prošel
- pod 0.5 → neprošel

Pro školu ale může být praktičtější přísnější pravidlo, například:

- **pod 0.4** → student je rizikový a měl by dostat varování
- **0.4 až 0.6** → nejistý případ, vhodná individuální kontrola
- **nad 0.6** → pravděpodobně projde

---

## 7. Interpretace modelů

### Co znamenají koeficienty?

- u **lineární regrese** koeficient říká, o kolik se změní predikované skóre, když se daná proměnná zvýší o 1 a ostatní zůstanou stejné
- u **logistické regrese** kladný koeficient zvyšuje šanci na průchod, záporný ji snižuje

### Co zvyšuje šanci na úspěch?

Nejvíce:

- vyšší `previous_score`
- vyšší `attendance`
- více `study_hours`

### Co ji snižuje?

V tomto datasetu hlavně vyšší `coffee_cups`.

### Dává to smysl?

Ano. Je logické, že lepší předchozí výsledky, dobrá docházka a více učení vedou k lepšímu výkonu.

---

## 8. Rozdíl mezi lineární a logistickou regresí

| Model | Co předpovídá | Výstup |
|---|---|---|
| Lineární regrese | konkrétní výsledek studenta | číslo, např. 81.7 |
| Logistická regrese | zda student projde | pravděpodobnost a třída 0/1 |

### Jednoduše řečeno

- **lineární regrese** = „Kolik bodů asi student dostane?“
- **logistická regrese** = „Jaká je šance, že student projde?“

---

## 9. Jak bych model použil v praxi

Škola by mohla model použít jako včasné varování.

Například:

- pokud má student nízkou predikovanou pravděpodobnost úspěchu, může dostat doporučení na doučování
- třídní učitel může sledovat rizikové studenty dříve, než opravdu propadnou
- škola může zjistit, že největší problém je třeba v docházce nebo nízké studijní aktivitě

### Návrh pravidla varování

Studenta bych varoval například tehdy, když:

- `predict_proba(pass) < 0.40`

To znamená, že model odhaduje méně než 40% šanci na průchod.

---

## 10. Vlastní analýza

Zvolil jsem vlastní otázku:

**Mají studenti s vysokou docházkou výrazně lepší výsledky než studenti s nižší docházkou?**

Použil jsem alespoň 2 operace pandas:

- filtrování řádků podle podmínky (`attendance >= 85` a `< 85`)
- výpočet průměru (`mean()`)

### Výsledek

- průměrné skóre při docházce **>= 85** bylo výrazně vyšší než při docházce **< 85**

To podporuje závěr, že docházka je velmi důležitá.

---

## 11. Co musím umět vysvětlit u obhajoby

### Co model dělá

- lineární regrese odhaduje bodový výsledek
- logistická regrese odhaduje pravděpodobnost průchodu

### Co znamenají výstupy

- `predict()` u lineární regrese vrací číslo
- `predict()` u logistické regrese vrací 0 nebo 1
- `predict_proba()` vrací pravděpodobnosti

### Proč nestačí jen opsat kód

Protože cílem zadání je pochopit:

- jak se data čistí
- jak se vybírají vstupy a výstup
- jak model funguje
- jak interpretovat výsledky pro rozhodování

---

## 12. Jak spustit řešení

```bash
python linear_regression_solution.py
python logistic_regression_solution.py
```

---

## Závěr

Z dat vyplývá, že výkon studenta nejvíce souvisí s předchozími výsledky, docházkou a studijním časem. Lineární regrese je vhodná pro odhad konkrétního skóre, zatímco logistická regrese je vhodná pro rozhodnutí, zda student projde. Oba modely na malém datasetu vyšly velmi dobře, ale kvůli malému počtu řádků je nutné výsledky interpretovat opatrně.
