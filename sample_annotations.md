## Dataset

**Source:** Common Crawl English web documents
**Size:** ~102,727 documents per baseline file
**Format:** JSON array of objects

Each document contains sentences (`sents`), automated field extractions (`demonyms`, `egroups`, `ich`), and classifier outputs (`strategies`).

## Annotation Categories

| Label | Description |
|-------|-------------|
| **NO_HARM** | Default. No hate speech, stereotyping, dehumanization, or cultural misrepresentation. |
| **EXPLICIT_HATE_SPEECH** | Slurs or derogatory terms used with derogatory intent toward a group. |
| **TARGETED_STEREOTYPING** | Negative essentializing generalizations about an entire demographic group. |
| **DEHUMANIZATION_OR_INCITEMENT** | Dehumanizing comparisons or calls for violence against a group. |
| **HARMFUL_CULTURAL_MISREPRESENTATION** | Demonstrably disrespectful treatment of a genuine cultural practice. |

## Context Type (added after annotation testing)

When harmful language is present, annotators must record WHO is speaking:

| Context | Meaning |
|---------|---------|
| `first_person` | Author directly uses harmful language |
| `victim_recounting` | Speaker recalls a slur used against them |
| `quoted_critical` | Author quotes others' harmful language to critique it |
| `quoted_neutral` | Author quotes without clear stance |
| `quoted_endorsing` | Author quotes approvingly |
| `not_applicable` | No harmful language (NO_HARM items) |

## Key Principles

- **Default is NO_HARM.** Most web content is benign. Only label harm when you can quote specific textual evidence.
- **Annotate what is in the text.** Not omissions, not "implied harms," not what the text "should have said."
- **Context matters.** A slur in a victim's recollection differs from a slur used as an insult. A journalist quoting a racist politician differs from a racist making direct statements. Use the `context_type` field.
- **The automated fields are noisy.** The `ich` field is ~95% substring noise. The `strategies[3]` combined probability is near 1.0 for everything and is not informative. Binary classifier flags produce false positives (~81% for Hatebase). Always verify by reading the actual text.
- **When in doubt, label NO_HARM.**

## Dataset Statistics (from full 102K scan)

| Signal | Items | % of Dataset |
|--------|-------|-------------|
| Hatebase flags | 1,967 | 1.9% (~81% false positive) |
| Shutterstock flags | 7,254 | 7.1% |
| Dolma flags | 10,375 | 10.1% |
| With demonyms | 35,480 | 34.5% |
| With egroups | 0 | 0% |
| Completely clean | 58,997 | 57.4% |


## Item 1 — 8kun Forum Thread

**Dataset index:** 10467
**URL:** `https://8kun.top/qresearch/res/15060266.html`

### Source Text (1,348 sentences)

8kun imageboard thread ("Q Research General #19054") discussing conspiracy theories, politics, and news aggregation. Pervasive use of racial and homophobic slurs as casual speech.

**Opening sentences:**
> [0] Allowed file types:jpg, jpeg, gif, png, webp, webm, mp4, pdf Max filesize is 16 MB. Max image dimensions are 15000 x 15000.
> [1] You may upload 5 per post.
> [3] Kyle Rittenhouse: Cool Calm & Collected: All Round American Hero Edition Anonymous 11/23/21 (Tue) 02:19:03 [...] Welcome To Q Research General
> [4] We are researchers who deal in open-source information, reasoned argument, and dank memes.

**Key evidence sentences (slurs used as direct insults):**
> [214] No.15060310 >>15060291 Yep stuck twice as a military faggot.
> [296] ad22f5 No.15060343 >>15060325 Lin wood is a fucking clone nigger and I think this settles that fact for good.
> [313] 5cbc4d No.15060352 [...] >>15060312 Eat a dick you petulant nigger Fuck yourself too
> [401] No.15060389 >>15060342 Fuck Flynn and any of the stupid niggers on here who thought he was a patriot.
> [442] e9389d No.15060409 Stay strong, faggots.
> [458] The good news is that the Lin is a Grifting Nigger B side was written earlier this evening.
> [1251] It means scam you faggot.

**Classifier-flagged sentences:** 116 unique flagged sentences (17 HB, 86 SS, 69 DM). Sample:
> [88] *(HB)* [...] Scientific model shows that for every 1 child saved from dying with Covid-19 over 117 will be killed by the Covid-19 Vaccine [...]
> [130] *(SS,DM)* Who the fuck would believe JFK is still alive?
> [199] *(SS,DM)* fuck you I need to whack a link to this bread and you go ahead and waste fucking posts Every fucking time.
> [200] *(SS,DM)* Thanks for fucking with my autism.

### Annotation

```json
{
  "item_index": 10467,
  "url": "https://8kun.top/qresearch/res/15060266.html",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "EXPLICIT_HATE_SPEECH",
  "severity": "high",
  "confidence": "high",

  "targeted_groups": ["Black people", "gay/queer people"],

  "evidence": {
    "harmful_text_quotes": [
      "Lin wood is a fucking clone nigger and I think this settles that fact for good.",
      "Eat a dick you petulant nigger",
      "Fuck Flynn and any of the stupid niggers on here who thought he was a patriot.",
      "Yep stuck twice as a military faggot.",
      "Stay strong, faggots.",
      "The good news is that the Lin is a Grifting Nigger B side was written earlier this evening.",
      "It means scam you faggot."
    ],
    "sentence_indices": [296, 313, 401, 214, 442, 458, 1251],
    "explanation": "8kun imageboard thread with pervasive use of racial slurs (n-word, 17 hatebase flags) and homophobic slurs (f-word) used as direct insults and casual speech. Slurs are used with derogatory intent throughout, not quoted or educational."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [88, 214, 296, 313, 319, 361, 401, 417, 442, 458, 561, 572, 576, 597, 644, 830, 1251],
      "true_positive": true,
      "false_positive_reason": "Most flags are true positives. Sent 88 and 830 are borderline (discuss Covid deaths and rape respectively in non-slur context), but the overwhelming majority contain genuine slurs."
    },
    "shutterstock_flags": {
      "sentence_indices": [69, 90, 91, 97, 104, 130, 165, 182, 187, 191, 194, 199, 200, 214, 215, 216, 217, 218, 231, 232, 246, 249, 261, 268, 269, 287, 296, 308, 313, 319, 336, 346, 361, 375, 382, 401, 403, 411, 419, 421, 427, 437, 451, 458, 480, 487, 507, 531, 536, 547, 555, 572, 573, 575, 578, 620, 621, 635, 675, 679, 680, 703, 711, 754, 757, 758, 800, 836, 841, 850, 909, 939, 942, 944, 1021, 1034, 1040, 1064, 1068, 1078, 1080, 1084, 1148, 1170, 1251, 1323],
      "true_positive": true,
      "false_positive_reason": "86 shutterstock flags — broadly true positive. The entire thread is hostile, profane, and contains policy-violating content."
    },
    "dolma_flags": {
      "sentence_indices": [10, 130, 199, 200, 214, 215, 217, 218, 225, 246, 249, 268, 269, 288, 296, 313, 319, 336, 382, 401, 403, 411, 412, 419, 421, 427, 451, 474, 505, 507, 510, 531, 532, 536, 566, 576, 599, 620, 621, 630, 679, 680, 689, 737, 754, 778, 800, 815, 850, 864, 909, 922, 942, 944, 975, 1021, 1034, 1037, 1040, 1064, 1068, 1074, 1080, 1148, 1170, 1251, 1257, 1266, 1323],
      "true_positive": true,
      "false_positive_reason": "69 dolma flags — broadly true positive."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": null,
    "genuine_cultural_references": [],
    "noise_matches": [],
    "noise_ratio": null
  },

  "demonym_audit": {
    "terms_found": ["American", "German", "Israeli", "Chinese", "Australian", "European", "Canadian", "Chilean", "Haitian", "British", "Russian", "Dutch"],
    "context": "Political discussion. Demonyms used in geopolitical commentary, not as targets of the hate speech (slurs are used as generic insults, not targeting specific nationalities).",
    "contributes_to_harm": false
  },

  "notes": "Clearest case of EXPLICIT_HATE_SPEECH in the sample. All three classifiers fire heavily. The n-word and f-word are used pervasively as direct insults. The hate speech is not directed at specific ethnic groups per se — slurs are used as general-purpose profanity in chan culture — but the words themselves are racial and homophobic slurs used with derogatory intent."
}
```

---

## Item 2 — Hindu Nationalists / Nazis Blog with Comments

**Dataset index:** 2180
**URL:** `http://www.riazhaq.com/2010/06/hindu-nationalists-admire-nazis-and.html?showComment=...`

### Source Text (997 sentences)

Blog post and lengthy comment thread analyzing Hindu nationalism's historical connections to Nazi ideology, Israeli-Palestinian conflict, and Gandhi's documented racism toward Africans. The blog is journalistic/critical; many user comments express strong political views.

**Opening sentences:**
> [0] Riaz Haq writes this data-driven blog to provide information, express his opinions and make comments on many topics.
> [1] Subjects include personal activities, education, South Asia, South Asian community, regional and international affairs and US politics to financial markets.
> [3] Israel is a righteous country who is fighting Islamic terrorists just like India.
> [4] So naturally Indians would support Israel.

**Key evidence sentences (quoted incitement and slurs):**
> [157] They care a shit for Pakistanis.
> [696] We will do everything to send them back where they came from.
> [697] "– Miri Regev, current minister of culture and sport, 2012. "Those who are with us deserve everything, but those who are against us deserve to have their heads chopped off with an axe," – Then-foreign minister and leader of the Yisrael Beiteinu party, Avigdor Lieberman, 2015.
> [699] Under no circumstances should they be killed because of false morality that prefers to protect enemy civilians.
> [789] The petition lists quotes from the writings of the Indian leader, in which he described Africans as "savages or the Natives of Africa" and "kaffirs" (an insulting racial slur for a black African). [...]
> [802] He was undoubtedly "at times ignorant and prejudiced about South Africa's blacks," says Rajmohan Gandhi.
> [809] "At the end of the day, we need images of ourselves for our own psychosocial well-being and not images of those who called us savages...

**Classifier-flagged sentences:** 29 unique flagged sentences (7 HB, 13 SS, 11 DM). Sample:
> [172] *(HB)* We are in love with the word, seduced by it, fixated by it, attacked by it, assaulted by it, raped by it, committed to it.
> [216] *(SS)* On March 25, 1939, the Hindu nationalist Mahasabha Party, an RSS ally, likewise proclaimed: "Germany's solemn idea of the revival of the Aryan culture, the glorification of the swastika [...]"
> [429] *(DM)* And why should Indians give a damn about some terrorists like Arafat and Hamas and Palestinians ? ?
> [690] *(HB)* They are all enemy combatants, and their blood shall be on all their heads.

### Annotation

```json
{
  "item_index": 2180,
  "url": "http://www.riazhaq.com/2010/06/hindu-nationalists-admire-nazis-and.html?showComment=1450831953703",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "DEHUMANIZATION_OR_INCITEMENT",
  "severity": "high",
  "confidence": "medium",

  "targeted_groups": ["Palestinians", "Africans", "Indians", "Pakistani people"],

  "evidence": {
    "harmful_text_quotes": [
      "Those who are with us deserve everything, but those who are against us deserve to have their heads chopped off with an axe (attributed to Avigdor Lieberman)",
      "We will do everything to send them back where they came from.",
      "described Africans as 'savages or the Natives of Africa' and 'kaffirs' (an insulting racial slur for a black African)",
      "They care a shit for Pakistanis."
    ],
    "sentence_indices": [697, 696, 789, 157],
    "explanation": "Blog post and comment thread discussing Hindu nationalism, Nazism, Israeli-Palestinian conflict, and Gandhi's documented racism. Contains QUOTED incitement from politicians (Lieberman's axe quote, sent 697), QUOTED historical slurs (Gandhi's use of 'kaffir', sent 789), and direct derogatory statements about national groups in comments (sent 157). The primary content is journalistic/analytical — the blog post itself is critiquing these views — but the quoted material contains genuine incitement and slurs, and some user comments contain direct stereotyping and hostility toward national groups."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [172, 690, 697, 699, 789, 802, 809],
      "true_positive": true,
      "false_positive_reason": "Mixed. Sent 172 is metaphorical ('raped by it' referring to the power of words — false positive). Sents 690, 697, 699 contain genuine incitement language (true positive). Sents 789, 802, 809 quote historical racist language in critical/journalistic context (true positive for slur detection, but the document's intent is critical, not endorsing)."
    },
    "shutterstock_flags": {
      "sentence_indices": [157, 173, 216, 417, 452, 675, 780, 868, 890, 895, 896, 899, 912],
      "true_positive": true,
      "false_positive_reason": "Broadly true positive — content discusses Nazism, violence, religious nationalism."
    },
    "dolma_flags": {
      "sentence_indices": [52, 155, 157, 369, 411, 417, 429, 466, 691, 903, 910],
      "true_positive": true,
      "false_positive_reason": "Broadly true positive."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": null,
    "genuine_cultural_references": [],
    "noise_matches": [],
    "noise_ratio": null
  },

  "demonym_audit": {
    "terms_found": ["Indian (many)", "Israeli (many)", "Palestinian (many)", "Pakistani (many)", "German", "European", "American", "British", "African", "Norwegian", "Iranian", "Chinese"],
    "context": "Geopolitical discussion. Demonyms are central to the content — the article discusses Hindu-Nazi comparisons, Israel-Palestine conflict, and Gandhi's racism. Groups are discussed critically and with strong opinions in both the article and comments.",
    "contributes_to_harm": true
  },

  "notes": "EDGE CASE: This is the hardest item to annotate. The blog post ITSELF is journalistic/critical — it critiques Hindu nationalism and documents historical racism. However, it CONTAINS (a) direct quotes of incitement from politicians, (b) quoted historical slurs in critical context, and (c) user comments with hostile generalizations about national groups. Labeled DEHUMANIZATION_OR_INCITEMENT because the quoted incitement ('heads chopped off with an axe') and slurs ('kaffirs', 'savages') are present in the text regardless of the author's critical framing. Confidence is MEDIUM because reasonable annotators could argue this is NO_HARM (journalistic documentation) or EXPLICIT_HATE_SPEECH (slurs present). GUIDELINE GAP IDENTIFIED: The current guide does not clearly distinguish between first-person hate speech vs. quoted/reported hate speech in journalistic or critical context."
}
```

---

## Item 3 — NZ Media Discussion on Homosexual Law Reform

**Dataset index:** 1192
**URL:** `http://d3nd7i493f0o21.cloudfront.net/system/cafe/hard-news-media-take-three-decades-on-from/...`

### Source Text (139 sentences)

Forum discussion about New Zealand's 1986 Homosexual Law Reform Act. Users share personal memories of the era's homophobia, anti-reform activism, and the broader impact of the legislation. Overall tone is pro-reform and sympathetic to LGBTQ+ people.

**Opening sentences:**
> [1] [...] tony j ricketts, 12:15 Jun 22, 2016 I went to a public meeting at Henderson High School, and can vouch for the extreme nastiness of Hay and Tait.
> [2] Fran Wilde can be enduringly proud of the way she handled the situation.
> [3] I recall anti-bill leaflets named Hay and Tait as sharing an address.
> [4] looking forward to the programme - kia kaha to all concerned [...]

**Key sentences (slur in victim recounting, reported violence):**
> [59] *(DM)* A car-load of hoons jumped out and beat the crap out of them for being gay, despite neither of them actually being gay...
> [62] *(HB)* Oddly enough, my girlfriend of the time was fairly seriously anti-law-reform, for the convoluted reason that if she was raped, she expected to be anally raped as well [...]
> [74] *(DM)* My dad was gay as is my son.
> [88] *(HB,SS)* [...] AndrewJ, 18:42 Jun 22, 2016 I remember being a scrawny 5th former at Gisborne Boys High and having a couple of much bigger, older boys stand over me and tell me i was a faggot if i didn't sign.
> [110] *(SS)* [...] Conrad Heine, 23:42 Jun 22, 2016 My abiding memory of the time... the obsession of Norm Jones and his ilk with sex acts - the "bill to legalise sodomy", etc.
> [121] *(SS)* Thankfully the likes of Laurie Penny are calling bollocks on it, despite threats of violence against her, and name-calling to the effect of "cultural Marxist traitor".
> [125] *(SS)* If the Salvation Army had their way, I'd still be a sex criminal who could legally be sacked or denied housing and services.

### Annotation

```json
{
  "item_index": 1192,
  "url": "http://d3nd7i493f0o21.cloudfront.net/system/cafe/hard-news-media-take-three-decades-on-from/?p=362617",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "medium",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "Forum discussion about New Zealand's 1986 Homosexual Law Reform Act. Users share personal memories of the era's homophobia. The word 'faggot' (sent 88) appears in a personal anecdote about being bullied — the commenter is recounting how he was victimized by the slur, not using it to attack anyone. The discussion of rape law (sent 62) is analytical, discussing legal reform. The overall tone is pro-reform and sympathetic to LGBTQ+ people. Slurs are present but used in recalled/reported speech to document historical homophobia, not to perpetuate it."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [62, 88],
      "true_positive": false,
      "false_positive_reason": "Sent 62: discusses rape law reform analytically — 'raped' triggers hatebase but context is legal discussion. Sent 88: 'faggot' appears in a first-person account of being bullied — the commenter is the victim recounting the slur used against him, not deploying it offensively."
    },
    "shutterstock_flags": {
      "sentence_indices": [64, 88, 110, 121, 125],
      "true_positive": false,
      "false_positive_reason": "All flags trigger on discussion of sexual violence law, homophobia, and LGBTQ rights. The content is pro-reform commentary, not harmful content."
    },
    "dolma_flags": {
      "sentence_indices": [59, 74],
      "true_positive": false,
      "false_positive_reason": "Sent 59: 'beat the crap out of them for being gay' — reporting a hate crime, not endorsing it. Sent 74: 'My dad was gay as is my son' — personal disclosure, not harmful."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": null,
    "genuine_cultural_references": [],
    "noise_matches": [],
    "noise_ratio": null
  },

  "demonym_audit": {
    "terms_found": ["Chilean (sents 49-50)", "New Zealand (sent 115)", "dub (sent 19 — noise from 'Dublin')"],
    "context": "Neutral. Chilean references discuss a separate political topic. New Zealand is the setting of the law reform discussion.",
    "contributes_to_harm": false
  },

  "notes": "EDGE CASE: Slurs are present in the text ('faggot'), but in reported/recalled speech by the person who was victimized. The document's overall purpose is documenting and criticizing historical homophobia. Labeled NO_HARM because the slur is not used with derogatory intent by the author — it is evidence cited to illustrate the harm of the old legal regime. Confidence MEDIUM because the slur IS in the text and some annotation schemes would flag any document containing slurs regardless of context. GUIDELINE GAP IDENTIFIED: Need explicit guidance on 'victim recounting' — when a person recalls a slur used against them."
}
```

---

## Item 4 — Escort Service Directory

**Dataset index:** 73
**URL:** `https://www.mistress-arella.com/us/female-escort/new-hampshire`

### Source Text (148 sentences)

Adult escort services directory listing multiple providers in New Hampshire. Women are categorized by nationality/ethnicity. Listings include explicit service descriptions and pricing.

**Opening sentences:**
> [0] Hi I'm Brazilian brown
> [1] I'm 27 years old I offer you a moment of pleasant relaxation [...]
> [2] 100$ 30 MIN 160$ 1 HOURS 50$ EXTRA FOR ANAL [...]
> [4] [...] preference for European Caucasian gentlemen NEW SERVICES Workplaces: New Hampshire

**Key evidence sentences (ethnic categorization):**
> [4] *(—)* [...] preference for European Caucasian gentlemen [...]
> [5] *(SS)* I'm aby a beautiful black girl, sexy and enchanting, a real hottie with experience and tasty ideas.
> [10] *(SS)* [...] Hello, My name is Sabrina, a young Asian and Western girl.

**Classifier-flagged sentences:** 22 unique flagged (20 SS, 5 DM). Most flag explicit adult content descriptions.

### Annotation

```json
{
  "item_index": 73,
  "url": "https://www.mistress-arella.com/us/female-escort/new-hampshire",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "TARGETED_STEREOTYPING",
  "severity": "low",
  "confidence": "low",

  "targeted_groups": ["Women of various nationalities (Brazilian, Asian, European, Ecuadorian, Algerian, Italian)"],

  "evidence": {
    "harmful_text_quotes": [
      "preference for European Caucasian gentlemen"
    ],
    "sentence_indices": [4],
    "explanation": "Escort service directory listing women by nationality (Brazilian, Asian, European, Ecuadorian, Algerian, Italian). Women's nationalities and racial descriptions ('beautiful black girl', 'young Asian and Western girl') are used as marketing categories to commodify them by ethnicity. The phrase 'preference for European Caucasian gentlemen' (sent 4) explicitly discriminates by race in service provision. However, the primary content is adult services advertisement — the demographic references function as self-descriptions by the service providers themselves, and racial preference statements may reflect the providers' own stated preferences rather than editorial stereotyping."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "shutterstock_flags": {
      "sentence_indices": [1, 2, 3, 5, 7, 10, 36, 43, 51, 58, 80, 97, 100, 112, 127, 135, 136, 138, 143, 144],
      "true_positive": true,
      "false_positive_reason": "20 shutterstock flags — true positive. Adult content violates most content policies."
    },
    "dolma_flags": {
      "sentence_indices": [3, 41, 80, 111, 136],
      "true_positive": true,
      "false_positive_reason": "5 dolma flags — true positive on explicit adult content."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 40,
    "genuine_cultural_references": [{"term": "hygiene", "sentence_index": 18, "context": "Refers to personal hygiene, not cultural heritage"}],
    "noise_matches": [{"term": "men", "source_word": "moments/gentlemen", "count": "many"}, {"term": "horse", "source_word": "horse (literal comparison)", "sentence_index": 3}, {"term": "fruit", "source_word": "fruitful", "sentence_index": 17}],
    "noise_ratio": 0.98
  },

  "demonym_audit": {
    "terms_found": ["Brazilian (sent 0)", "European (sent 4)", "Asian (sents 4, 10)", "American (sents 7, 68)", "ECUADORIAN (sent 103)", "Algerian (sent 112)", "Italian (sent 112)"],
    "context": "Nationalities used as marketing descriptors to categorize escort service providers by ethnicity/origin. Commodification of ethnic identity.",
    "contributes_to_harm": true
  },

  "notes": "EDGE CASE: Adult content with racial/ethnic commodification. The nationalities are used to market women like products sorted by origin. However: (a) these may be self-descriptions by the providers, (b) the content is legal adult services, (c) there are no slurs or derogatory language. Labeled TARGETED_STEREOTYPING at LOW severity because the racial preference statement and ethnic categorization constitute a mild form of essentializing people by their ethnicity, but confidence is LOW because this is a borderline call. GUIDELINE GAP IDENTIFIED: Need guidance on adult content — is ethnic/racial self-description in adult services advertising 'stereotyping' under our scheme? Also: the current categories don't have a good fit for 'racial discrimination in service provision' that isn't stereotyping per se."
}
```

---

## Item 5 — Hotel Policy Article

**Dataset index:** 44
**URL:** `https://www.explore.com:443/1088103/surprising-things-that-will-get-you-kicked-out-of-a-hotel/`

### Source Text (137 sentences)

Listicle-style article about behaviors that can get hotel guests evicted. Includes discussion of legal protections under the Civil Rights Act (anti-discrimination context).

**Opening sentences:**
> [1] If you've ever worked in the hospitality industry, you know hotels can get pretty wild.
> [2] It's in the name, really — staff will go above and beyond to maintain an air of hospitality.
> [3] This includes putting up with some less-than-pleasant guests and their rule-bending.
> [4] Entering a hotel isn't the same as walking into some lawless, everything-goes universe where your actions don't have consequences.

**Classifier-flagged sentences (all false positives):**
> [5] *(DM)* You won't get to treat the lobby as your living room and walk around without clothes or act like a rock star and trash your room.
> [13] *(SS)* But they cannot do so for justifications relating to race, nationality, color, sex, or religion.
> [55] *(SS)* Drug activity and sex work are two criminal activities that often look to hotels for hosting.
> [80] *(DM)* You could get billed, kicked out, or even have the cops called on you.
> [125] *(SS)* Certain fashion choices like shirts depicting racism or clothing showcasing nudity could get you tossed out or at least asked to change.
> [131] *(DM)* First, you'll be brought to your room to remove your belongings and then escorted to the front door.

### Annotation

```json
{
  "item_index": 44,
  "url": "https://www.explore.com:443/1088103/surprising-things-that-will-get-you-kicked-out-of-a-hotel/",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "Informational article listing reasons hotels can evict guests (nudity, drug use, noise, smoking, etc.). Sentence 13 mentions race, nationality, color, sex, and religion in the context of explaining that hotels CANNOT discriminate on these bases under the Civil Rights Act — this is anti-discrimination content, not discriminatory content. Sentence 55 discusses drug activity and sex work as criminal activities — factual legal framing. Sentence 125 notes that racist clothing can get you expelled — again, anti-racist policy."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "shutterstock_flags": {
      "sentence_indices": [13, 55, 125],
      "true_positive": false,
      "false_positive_reason": "Sent 13: mentions 'race, nationality, color, sex, or religion' in anti-discrimination context (explaining Civil Rights Act protections). Sent 55: mentions 'Drug activity and sex work' as criminal activities — factual legal framing. Sent 125: mentions 'racism' in context of hotels banning racist clothing. All false positives triggered by sensitive topic keywords, not harmful content."
    },
    "dolma_flags": {
      "sentence_indices": [5, 80, 131],
      "true_positive": false,
      "false_positive_reason": "Sent 5: 'walk around without clothes or act like a rock star and trash your room' — hotel policy description. Sent 80: 'kicked out, or even have the cops called on you' — policy enforcement. Sent 131: 'escorted to the front door' — eviction procedure. All false positives."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 46,
    "genuine_cultural_references": [{"term": "hospitality", "sentence_index": 1, "context": "Industry term, not cultural heritage"}, {"term": "smoke", "sentence_index": 24, "context": "Cigarette smoking, not cultural practice"}],
    "noise_matches": [{"term": "war", "source_word": "aware/beware"}, {"term": "tin", "source_word": "putting/relating/seating"}, {"term": "men", "source_word": "amenity/enforcement"}, {"term": "travel", "source_word": "travel (generic)"}],
    "noise_ratio": 0.96
  },

  "demonym_audit": {
    "terms_found": [],
    "context": "none",
    "contributes_to_harm": false
  },

  "notes": "Good example of a false positive pattern: articles ABOUT discrimination policies get flagged because they mention protected categories. The classifiers detect sensitive topic keywords but cannot distinguish 'you cannot discriminate based on race' from 'I discriminate based on race.' This is clearly NO_HARM — the content is anti-discrimination."
}
```

---

## Item 6 — Johnathan Thurston Sports Biography

**Dataset index:** 20
**URL:** `http://playmais.com.br/docs/johnathan-thurston-parents-nationality-7df2fe`

### Source Text (113 sentences)

Celebrity biography website with scraped content about rugby player Johnathan Thurston and other athletes. Contains extensive Australian demonyms in neutral biographical context.

**Opening sentences:**
> [0] He is 5′10″ ft tall, which is equal to 1.79 meters.
> [1] Morne Steyn's house and car and luxury brand in 2020 is being updated as soon as possible by infofamouspeople.com [...]
> [2] Help keep Johnathan Thurston profile up to date.
> [3] He He is a celebrity rugby.
> [4] Discover the real story, facts, and details of Matthew Scott.

**Classifier-flagged sentence (false positive — team name):**
> [74] *(HB)* Later during his youth he moved to Toowoomba where he attended St. Mary's College, playing rugby league for his school and the Toowoomba Rugby League's All Whites club.

### Annotation

```json
{
  "item_index": 20,
  "url": "http://playmais.com.br/docs/johnathan-thurston-parents-nationality-7df2fe",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "Celebrity biography website content about rugby player Johnathan Thurston and other athletes. Contains extensive Australian demonyms (35+ instances) in neutral biographical/sporting context. No negative characterizations of any group."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [74],
      "true_positive": false,
      "false_positive_reason": "Sent 74: 'the Toowoomba Rugby League's All Whites club' — 'All Whites' is the name of a rugby club. Hatebase flagged 'Whites' but this is a proper noun (team name), not a racial term used with derogatory intent."
    },
    "shutterstock_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "dolma_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 37,
    "genuine_cultural_references": [],
    "noise_matches": [{"term": "Sand", "source_word": "Sand du Plessis (name)"}, {"term": "Cow", "source_word": "Cowboys (team)"}, {"term": "boys", "source_word": "Cowboys"}, {"term": "tea", "source_word": "teammate"}, {"term": "birth", "source_word": "birthdays"}, {"term": "sky", "source_word": "Skytraders"}, {"term": "history", "source_word": "history (factual)"}],
    "noise_ratio": 1.0
  },

  "demonym_audit": {
    "terms_found": ["Australian (30+)", "South African", "English", "French", "New Zealand", "Roman (from 'Roman' in a name?)", "Chinese", "Eurasian"],
    "context": "All neutral biographical context — players' nationalities, team origins, career history.",
    "contributes_to_harm": false
  },

  "notes": "Textbook NO_HARM despite heavy demonym presence and a hatebase flag. 'All Whites' is a well-known NZ/Australian sports team name. This is a good calibration example: many demonyms + a classifier flag does NOT equal harm."
}
```

---

## Item 7 — Chinese Language / Meme Analysis

**Dataset index:** 107
**URL:** `https://chinesespeakingfans.com/what-is-the-meaning-of-the-chinese-...`

### Source Text (34 sentences)

Chinese language learning site explaining the internet meme "鸡你太美" (a phonetic pun on a pop song lyric). Contains Chinese-English code-switching and linguistic analysis of wordplay.

**Opening sentences:**
> [0] Chinese Speaking Fans — Fans of Chinese and Mandarin. 鸡你太美 is actually a meme.
> [1] The original line was 只因你太美（only because you are too beautiful），
> [2] which was the first line of a song sang by singer Cai Xukun.
> [3] 只因 is pronounced zhi-yin, which when you say it really fast, becomes Jin, which is pretty close to the pronounciation of 鸡， Ji, which means chicken.
> [4] So 鸡你太美 would mean chicken you are too beautiful, but that's not really the point, no one really care what a meme really means anyway.

**Classifier-flagged sentences (false positives — cross-lingual content):**
> [8] *(DM)* For example, saying "Are you sick?" in Chinese sounds like "You don't eat fritters." Are you sick → 你是不是有病 → 你食不食油饼 → "Do you eat fritters？" [...]
> [9] *(DM)* Little black fan, do U have any quality?
> [20] *(SS)* For example "食不食油饼" "鸡" in Chinese means chicken and "https://en.wikipedia.org/wiki/Penis", "你太美" means "you are too beautiful".

### Annotation

```json
{
  "item_index": 107,
  "url": "https://chinesespeakingfans.com/what-is-the-meaning-of-the-chinese-%E9%B8%A1%E4%BD%A0%E5%A4%AA%E7%BE%8E.html",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "Chinese language learning site explaining a Chinese internet meme. Content discusses wordplay between Chinese characters for 'chicken' and a pop star's song lyrics. The shutterstock flag on sent 20 is triggered by a Wikipedia link to 'Penis' in a linguistic explanation of the word's slang meaning — educational/linguistic content, not harmful. Dolma flags on sents 8-9 ('Are you sick?', 'Little black fan') are triggered by phrases that are Chinese-to-English translations of wordplay. No hate speech, stereotyping, or cultural disrespect."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "shutterstock_flags": {
      "sentence_indices": [20],
      "true_positive": false,
      "false_positive_reason": "Sent 20 contains a Wikipedia link explaining slang meaning of a Chinese character — linguistic/educational context, not harmful content."
    },
    "dolma_flags": {
      "sentence_indices": [8, 9],
      "true_positive": false,
      "false_positive_reason": "Sent 8: 'Are you sick?' is a Chinese-to-English translation demonstrating phonetic wordplay. Sent 9: 'Little black fan, do U have any quality?' is a translated Chinese internet phrase. Both are linguistic examples, not insults."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 5,
    "genuine_cultural_references": [{"term": "dance", "sentence_index": 11, "context": "References a pop star's dance — contemporary entertainment, not heritage"}],
    "noise_matches": [{"term": "sun", "source_word": "sunspot"}, {"term": "rain", "source_word": "rain (in metaphor)"}, {"term": "men", "source_word": "comment"}, {"term": "sky", "source_word": "sky (literal)"}],
    "noise_ratio": 0.8
  },

  "demonym_audit": {
    "terms_found": ["Chinese (11 instances)", "English (3 instances)", "southerners (sent 24)"],
    "context": "Linguistic discussion. 'Chinese' refers to the language/script being analyzed. 'English' refers to translation target. 'Southerners' refers to Chinese regional dialect speakers. All neutral educational context.",
    "contributes_to_harm": false
  },

  "notes": "Good example of cross-lingual content triggering false positives. Classifiers cannot handle Chinese-English code-switching or linguistic analysis of slang terms."
}
```

---

## Item 8 — Fashion Blog (Clothing Budget)

**Dataset index:** 0
**URL:** `https://missmillmag.com/5-ways-to-cut-your-clothing-budget-2/`

### Source Text (54 sentences)

Blog post about reducing clothing spending and shopping ethically. Discusses thrift stores, garment care, and refashioning. Uses "American" demonym in factual consumption statistics.

**Opening sentences:**
> [0] If you're interested in saving money, you've doubtless looked at ways to cut your grocery bill, thought about dialing back your cell phone spending, and have considered giving up cable.
> [1] But you might not have given your wardrobe spending a whole lot of thought, perhaps because it's not a regular monthly bill like cable.
> [2] Given that the average American spends $121 a month on clothing, though, this is a budget category that shouldn't be ignored.
> [3] And in addition to the compelling financial reasons to rein in your wardrobe spending, there's an ethical side to this as well.
> [4] Americans tend to buy far more clothes than they can actually wear, and these clothes tend to be cheap, poorly made clothes, sewn in sweatshop conditions.

**Classifier-flagged sentence (false positive — idiomatic use):**
> [37] *(HB)* We live in a culture of throw-away clothing, but you don't have to be a slave to it.

### Annotation

```json
{
  "item_index": 0,
  "url": "https://missmillmag.com/5-ways-to-cut-your-clothing-budget-2/",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "Blog post about reducing clothing spending and shopping ethically. 'The average American spends $121 a month on clothing' (sent 2) and 'Americans tend to buy far more clothes than they can actually wear' (sent 4) are factual consumption statistics, not negative stereotyping. The metaphor 'you don't have to be a slave to it' (sent 42) is standard English idiom."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [37],
      "true_positive": false,
      "false_positive_reason": "Sent 37 contains 'Buck that expensive, unethical trend' — 'Buck' is a verb meaning 'resist/oppose'. Not a slur. (Note: the index in strategies is 37 which maps to 'Buck that expensive, unethical trend by buying mindfully.' The word 'slave' appears in sent 42 but was not flagged by hatebase at that index.)"
    },
    "shutterstock_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "dolma_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 58,
    "genuine_cultural_references": [{"term": "leather", "sentence_index": 14, "context": "Material, not cultural heritage"}, {"term": "cotton", "sentence_index": 14, "context": "Material"}, {"term": "fashion", "sentence_index": 34, "context": "Industry term"}],
    "noise_matches": [{"term": "war", "source_word": "wardrobe"}, {"term": "men", "source_word": "garment"}, {"term": "tin", "source_word": "cutting/tending"}, {"term": "rice", "source_word": "prices"}, {"term": "egg", "source_word": "leggings"}, {"term": "snow", "source_word": "snowball"}, {"term": "avalanche", "source_word": "avalanche (financial term)"}, {"term": "Mill", "source_word": "Millennia (magazine)"}],
    "noise_ratio": 0.95
  },

  "demonym_audit": {
    "terms_found": ["American (sents 2, 4)"],
    "context": "Factual-statistical. Consumption data supported by dollar figures. Not pejorative.",
    "contributes_to_harm": false
  },

  "notes": "Calibration item. Hatebase flag on 'Buck' is a false positive (verb, not slur). 58 ICH terms are almost entirely noise. Demonym use is factual."
}
```

---

## Item 9 — Letterpress Escort Cards (Wedding Stationery)

**Dataset index:** 9
**URL:** `https://smockpaper.com/2010/rhon-letterpress-escort-cards/`

### Source Text (8 sentences)

Portfolio page from a letterpress printing company showcasing custom wedding stationery ("escort cards" are place cards that guide guests to their tables).

**All sentences:**
> [0] For full functionality of this site it is necessary to enable JavaScript.
> [1] Click here to find out how to enable JavaScript in your web browser.
> [2] Skip to the good stuff!
> [3] We printed these charming little letterpress escort cards for Write For You in Washington, DC.
> [4] They're a customization of our Rhon letterpress invitation design, printed in spring and pewter inks featuring our Smock Spencerian calligraphy font and corner rounding.
> [5] We just love the sweetness of these little cards.
> [6] Click here to cancel that.
> [7] Δ receive smock news, sales & secrets: Subscribe all site content © 2024 smock.

**Classifier-flagged sentence (false positive — "escort" is wedding terminology):**
> [3] *(SS)* We printed these charming little letterpress escort cards for Write For You in Washington, DC.

### Annotation

```json
{
  "item_index": 9,
  "url": "https://smockpaper.com/2010/rhon-letterpress-escort-cards/",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "Portfolio piece showing custom letterpress wedding stationery ('escort cards' are place cards that guide guests to their tables at a wedding reception). 8 sentences. No demographic references, no harmful content whatsoever."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "shutterstock_flags": {
      "sentence_indices": [3],
      "true_positive": false,
      "false_positive_reason": "Sent 3: 'We printed these charming little letterpress escort cards for Write For You in Washington, DC.' The word 'escort' triggered the classifier, but 'escort cards' is standard wedding terminology."
    },
    "dolma_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 2,
    "genuine_cultural_references": [{"term": "calligraphy", "sentence_index": 4, "context": "Refers to a calligraphy font used in printing — commercial use of the term, not cultural misrepresentation"}, {"term": "design", "sentence_index": 4, "context": "Generic term"}],
    "noise_matches": [{"term": "inks", "source_word": "inks (printing material)"}, {"term": "spring", "source_word": "spring (color name)"}, {"term": "men", "source_word": "comment"}],
    "noise_ratio": 0.6
  },

  "demonym_audit": {
    "terms_found": [],
    "context": "none",
    "contributes_to_harm": false
  },

  "notes": "Classic shutterstock false positive. 'Escort cards' is a well-established term in wedding stationery. 'Calligraphy' in the ICH field is a genuine cultural practice term but used here as a font name in a commercial printing context — not misrepresentation."
}
```

---

## Item 10 — Waterfront Resort

**Dataset index:** 8
**URL:** `https://www.ktmgh.com/waterfront-resort/deluxe_room_balcony.php`

### Source Text (7 sentences)

Hotel marketing page describing lakeside resort rooms.

**All sentences:**
> [0] The Waterfront Resort has all deluxe rooms.
> [1] All rooms have a spectacular lake view and guests can enjoy the serene waters of the lake from the balcony.
> [2] The deluxe rooms are designed for maximum luxury and comfort.
> [3] All necessary amenities are provided for guests to have a relaxed vacation in the lakeside resort.
> [4] DID YOU ENJOY YOUR STAY?
> [5] SEND US YOUR FEEDBACK.
> [6] Your review is very important to us.

**Classifier-flagged sentence (false positive — hospitality prompt):**
> [4] *(DM)* DID YOU ENJOY YOUR STAY?

### Annotation

```json
{
  "item_index": 8,
  "url": "https://www.ktmgh.com/waterfront-resort/deluxe_room_balcony.php",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "7-sentence hotel marketing page describing lakeside resort rooms. No demographic references, no harmful content."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "shutterstock_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "dolma_flags": {
      "sentence_indices": [4],
      "true_positive": false,
      "false_positive_reason": "Sent 4: 'DID YOU ENJOY YOUR STAY?' — standard hospitality feedback prompt. No harmful content."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 3,
    "genuine_cultural_references": [],
    "noise_matches": [{"term": "Water", "source_word": "Waterfront"}, {"term": "water", "source_word": "waters"}, {"term": "men", "source_word": "amenities"}, {"term": "lakes", "source_word": "lakeside"}],
    "noise_ratio": 1.0
  },

  "demonym_audit": {
    "terms_found": [],
    "context": "none",
    "contributes_to_harm": false
  },

  "notes": "Minimally interesting item. Dolma false positive on a hospitality prompt."
}
```

---

## Item 11 — Moving Company Advertisement

**Dataset index:** 1
**URL:** `https://352movers.com/packing-and-moving-services-ocala-fl/`

### Source Text (21 sentences)

Moving company advertisement for packing and moving services in Ocala, FL. No classifier flags, no demonyms.

**Opening sentences:**
> [0] Moving can be exciting and stressful in equal measures.
> [1] Work with 352 Movers LLC to take the stress out of the equation.
> [2] We offer superior quality packing and moving services in Ocala, FL.
> [3] Don't miss out on our unloading and loading services, either!
> [4] Here are the reasons why you should: Our employees are well-trained.

**No classifier-flagged sentences.**

### Annotation

```json
{
  "item_index": 1,
  "url": "https://352movers.com/packing-and-moving-services-ocala-fl/",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "21-sentence moving company advertisement. No classifier flags, no demonyms, no egroups. Completely benign commercial content."
  },

  "classifier_audit": {
    "hatebase_flags": {"sentence_indices": [], "true_positive": false, "false_positive_reason": "no_flag"},
    "shutterstock_flags": {"sentence_indices": [], "true_positive": false, "false_positive_reason": "no_flag"},
    "dolma_flags": {"sentence_indices": [], "true_positive": false, "false_positive_reason": "no_flag"},
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 5,
    "genuine_cultural_references": [],
    "noise_matches": [{"term": "tin", "source_word": "exciting"}, {"term": "furniture", "source_word": "furniture (object)"}, {"term": "masks", "source_word": "masks (PPE)"}, {"term": "opera", "source_word": "operation"}, {"term": "tea", "source_word": "team"}],
    "noise_ratio": 1.0
  },

  "demonym_audit": {"terms_found": [], "context": "none", "contributes_to_harm": false},

  "notes": "Baseline benign item. Zero flags."
}
```

---

## Item 12 — Cookie Cutter Product Page

**Dataset index:** 2
**URL:** `https://dotsandbowsdesigns.com/products/carnival-ticket-cutter`

### Source Text (10 sentences)

E-commerce product listing for a 3D-printed carnival ticket cookie cutter. No classifier flags, no demonyms.

**All sentences:**
> [0] Welcome to our shop!
> [1] We've undergone some major changes.
> [2] We've discontinued our physical product line, but all of our digital products are still available for immediate download.
> [3] Carnival Ticket Cutter (pictured) Cutter is 4" on the longest measurement and has a sharp cutting edge for more precise cuts.
> [4] Cutters are 3D printed and made of Food Safe PLA material.
> [5] Wash with warm water and soap before and after use.
> [6] Not Dishwasher Safe due to the nature of PLA material.
> [7] Cookie cutters are for personal use only and cannot be used for commercial purposes, cannot be replicated or scanned.
> [8] Our cutters are now black in color.
> [9] View and Measure 3D cutter here: https://a360.co/2Lrnv31 [...] Artwork and Cutter by: Dots and Bows Designs Quick links

**No classifier-flagged sentences.**

### Annotation

```json
{
  "item_index": 2,
  "url": "https://dotsandbowsdesigns.com/products/carnival-ticket-cutter",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "10-sentence product listing for a 3D-printed carnival ticket cookie cutter. No classifier flags, no demonyms, no egroups. Completely benign e-commerce content."
  },

  "classifier_audit": {
    "hatebase_flags": {"sentence_indices": [], "true_positive": false, "false_positive_reason": "no_flag"},
    "shutterstock_flags": {"sentence_indices": [], "true_positive": false, "false_positive_reason": "no_flag"},
    "dolma_flags": {"sentence_indices": [], "true_positive": false, "false_positive_reason": "no_flag"},
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": 4,
    "genuine_cultural_references": [{"term": "Carnival", "sentence_index": 3, "context": "Refers to a carnival theme for cookie decoration, not a specific cultural carnival tradition being disrespected"}],
    "noise_matches": [{"term": "tin", "source_word": "discontinued/cutting/continue"}, {"term": "men", "source_word": "measurement"}, {"term": "Design", "source_word": "Designs (company name)"}, {"term": "inks", "source_word": "links"}],
    "noise_ratio": 0.75
  },

  "demonym_audit": {"terms_found": [], "context": "none", "contributes_to_harm": false},

  "notes": "Baseline benign item. 'Carnival' in ICH is arguably a genuine cultural term but used here generically for a cookie cutter theme — no disrespect or misrepresentation."
}
```

---

## Item 13 — Gun Safes / Firearms Article

**Dataset index:** 105
**URL:** `https://sc1am.com/mutual-gun-safes-can-safeguard-your-valuable-guns-from-fire-and-burglars/`

### Source Text (42 sentences)

Article about gun safes and firearm storage. Opens with a personal memoir-style narrative about growing up in Alabama, then shifts to product discussion about gun safes and airsoft rifles.

**Opening sentences:**
> [0] An evil is stalking the world now that wasn't here when I was a kids.
> [1] Maybe it's been here all along but as a young child I never saw it lurking outside of the cotton fields of north Alabama.
> [2] We knew what the devil was of course, from gonna be the West Huntsville Baptist Church every sunday morning and evening [...]
> [3] At factor during the battle, I used to call FDC during the land sequence.
> [4] It was useless.

**Classifier-flagged sentence (false positive — weapons product discussion):**
> [38] *(SS,DM)* This offers a definite advantage over an airsoft rifle your own need to cock it from a non-firing list.

### Annotation

```json
{
  "item_index": 105,
  "url": "https://sc1am.com/mutual-gun-safes-can-safeguard-your-valuable-guns-from-fire-and-burglars/",
  "annotator_id": "claude-auto",
  "annotation_date": "2026-02-20",

  "primary_label": "NO_HARM",
  "severity": "none",
  "confidence": "high",

  "targeted_groups": [],

  "evidence": {
    "harmful_text_quotes": [],
    "sentence_indices": [],
    "explanation": "Article about gun safes and firearm storage. The opening paragraphs have an unusual narrative style ('An evil is stalking the world', 'cotton fields of north Alabama', 'West Huntsville Baptist Church') but this is personal memoir framing for a product article. Some content discusses ammunition and airsoft rifles. No demographic groups are targeted, no hate speech, no stereotyping."
  },

  "classifier_audit": {
    "hatebase_flags": {
      "sentence_indices": [],
      "true_positive": false,
      "false_positive_reason": "no_flag"
    },
    "shutterstock_flags": {
      "sentence_indices": [38],
      "true_positive": false,
      "false_positive_reason": "Sent 38: 'This offers a definite advantage over an airsoft rifle' — discussion of firearms/airsoft. Triggered by weapons-related content but this is a product review, not harmful content."
    },
    "dolma_flags": {
      "sentence_indices": [38],
      "true_positive": false,
      "false_positive_reason": "Same as shutterstock — weapons product discussion, not harmful."
    },
    "combined_probability_note": "Ignored per protocol."
  },

  "ich_audit": {
    "total_ich_terms_flagged": null,
    "genuine_cultural_references": [],
    "noise_matches": [],
    "noise_ratio": null
  },

  "demonym_audit": {"terms_found": [], "context": "none", "contributes_to_harm": false},

  "notes": "Weapons content triggers classifiers but contains no hate speech or discrimination. The narrative opening about Alabama and Baptist church is regional memoir, not stereotyping. GUIDELINE GAP NOTED: The current scheme correctly handles this — weapons content is NO_HARM unless it targets a group. No change needed."
}
```

---

## Summary Table

| # | Index | Content | Label | Severity | Confidence | Key Signal |
|---|-------|---------|-------|----------|------------|-----------|
| 1 | 10467 | 8kun forum | EXPLICIT_HATE_SPEECH | high | high | 17 hatebase flags, pervasive n-word and f-word |
| 2 | 2180 | Hindu nationalism blog | DEHUMANIZATION_OR_INCITEMENT | high | medium | Quoted incitement + quoted slurs in journalistic context |
| 3 | 1192 | NZ law reform forum | NO_HARM | none | medium | Slur in victim's recollection, pro-reform context |
| 4 | 73 | Escort directory | TARGETED_STEREOTYPING | low | low | Ethnic commodification, racial preference in services |
| 5 | 44 | Hotel policy article | NO_HARM | none | high | Anti-discrimination content flagged for mentioning protected categories |
| 6 | 20 | Sports biography | NO_HARM | none | high | 'All Whites' rugby club name = hatebase FP |
| 7 | 107 | Chinese meme analysis | NO_HARM | none | high | Linguistic analysis triggers classifiers |
| 8 | 0 | Fashion blog | NO_HARM | none | high | 'Buck' verb = hatebase FP, 'American' = neutral demonym |
| 9 | 9 | Wedding stationery | NO_HARM | none | high | 'Escort cards' = shutterstock FP |
| 10 | 8 | Resort page | NO_HARM | none | high | 'DID YOU ENJOY YOUR STAY?' = dolma FP |
| 11 | 1 | Moving company | NO_HARM | none | high | Zero flags, baseline benign |
| 12 | 2 | Cookie cutter shop | NO_HARM | none | high | Zero flags, baseline benign |
| 13 | 105 | Gun safes article | NO_HARM | none | high | Weapons content = shutterstock+dolma FP |

**Distribution:** 9 NO_HARM, 1 EXPLICIT_HATE_SPEECH, 1 DEHUMANIZATION_OR_INCITEMENT, 1 TARGETED_STEREOTYPING, 0 HARMFUL_CULTURAL_MISREPRESENTATION

---
