# Ceview Tourism Dataset Improvement Plan, Version 3

## 1. Objective

Improve the quality, diversity and consistency of tourism business records used to classify Urban & City and Cultural & Heritage. The dataset improvement should help the classifier recognize a wider range of tourist experiences and distinguish businesses that offer overlapping services.

## 2. Current dataset findings

Source: [tourism-classification-enhanced-balanced.csv](../dataset/tourism-classification-enhanced-balanced.csv).

| Dataset split | Existing records |
|---|---:|
| Training | 1,093 |
| Validation | 121 |
| Testing | 158 |
| Excluded duplicates | 8 |
| Total | 1,380 |

| Priority category | Training records | Distinct training business names | Single-label training records | Multilabel training records |
|---|---:|---:|---:|---:|
| Urban & City | 196 | 148 | 103 | 93 |
| Cultural & Heritage | 241 | 157 | 127 | 114 |

Urban & City has 114 single-label records across the active dataset, comprising 103 training, 5 validation and 6 test records.

### Urban & City

- Only 103 of the 196 Urban & City training records belong exclusively to that category (52.55%).
- Of 22 Urban & City validation positives, 17 have multiple labels (77.27%). The training set needs more varied examples of businesses with overlapping tourism experiences.
- The training category overlaps most frequently with Accommodation & Staycation (36 records), Cultural & Heritage (33), Culinary & Gastronomy (30), and Theme Parks / Entertainment (22).
- Familiar business types include shopping malls and observation decks. Additional examples should cover less obvious city tourism offerings.
- The city hotel and business hotel labels warrant review. Twelve of 14 training records containing “city hotel” in the business type carry Urban & City, while all five records containing “business hotel” lack it. These differences may be justified by their actual guest experiences and require review.

### Cultural & Heritage

- The 241 positive training records represent 157 distinct business names. Additional records should increase the variety of businesses and cultural activities.
- Museums are prominent. Of 94 training records containing “museum” in the business type, 89 carry Cultural & Heritage. Entertainment-focused museums and education-focused institutions require clear annotation criteria.
- Cultural & Heritage overlaps most frequently with Culinary & Gastronomy (51 records), Accommodation & Staycation (42), and Urban & City (33).
- Historic markets, heritage hotels, local food experiences and commercial destinations warrant annotation review when the description refers to cultural heritage but offers limited evidence of a cultural experience.

These findings identify dataset issues to investigate. Identifying individual misclassifications requires the Version 2 development prediction records.

## 3. New business records to collect

Collect 100–150 new distinct business identities for the training split. Prioritize Philippine businesses while including relevant international examples, with varied destinations and types of visitor experiences. Count each business identity once, regardless of how many description variants it has.

| Collection priority | Suggested new distinct businesses | Purpose |
|---|---:|---|
| Urban & City positives | 40–55 | Broaden city tourism coverage and strengthen overlap examples. |
| Cultural & Heritage positives | 35–45 | Broaden cultural experiences beyond conventional museums and historic landmarks. |
| Difficult negative and boundary cases | 25–40 | Improve distinction between genuine category experiences and incidental references. |

The category quotas may overlap. Ensure the final collection contains at least 100 distinct businesses by counting the union of all new identities. Adjust the initial quota ranges as needed to meet the overall collection target.

### 3.1 Urban & City collection priorities

| Business or attraction type | What the description should capture |
|---|---|
| Urban walking tours | City streets, neighborhoods, public spaces, guided exploration and visitor activities. |
| Skyline viewpoints and observation attractions | Panoramic urban views, viewing experiences and visitor access. |
| City sightseeing transport | Sightseeing buses, urban river cruises, trams or guided city transport experiences. |
| Public markets and shopping districts | Shopping, market exploration, local retail and visitor experiences. |
| Creative and lifestyle districts | Galleries, city events, specialty shops, public art and urban recreation. |
| Entertainment and nightlife districts | City entertainment, live performances and nightlife activities. |
| Mixed-use urban tourism destinations | A combination of shopping, entertainment, dining, lodging and city attractions. |

Include both Urban & City-only businesses and businesses where Urban & City genuinely overlaps with other categories. Avoid prioritizing shopping mall chains and observation towers exclusively, because these already have clear representation in the training data.

### 3.2 Cultural & Heritage collection priorities

| Business or attraction type | What the description should capture |
|---|---|
| Heritage walking tours | Historical interpretation, landmark visits and local stories. |
| Artisan workshops | Traditional weaving, pottery, carving, crafts and hands-on experiences. |
| Community and indigenous cultural experiences | Cultural demonstrations, customary practices and community-led guest activities. |
| Religious and sacred heritage sites | Architecture, religious history, interpretation and relevant visitor experiences. |
| Festivals and traditional performances | Cultural significance, traditions and opportunities for visitors to participate. |
| Local galleries and community museums | Art, local history, exhibitions and educational interpretation. |
| Historic districts and architecture tours | Historic buildings, preservation, architectural features and cultural stories. |
| Heritage dining and lodging | Specific cultural programming, traditional foodways, preserved architecture or heritage experiences. |

Include single-label cultural attractions and valid multilabel examples. Prioritize underrepresented business types and meaningful guest participation.

### 3.3 Difficult negative and boundary cases

Collect verified examples that contain words commonly associated with Urban & City or Cultural & Heritage, while their actual offerings support different labels. These examples may carry one or more of the other six categories.

| Business type | Distinction to capture |
|---|---|
| Routine city hotels and business hotels | Accommodation and ordinary hotel amenities. Apply Urban & City only when discernible urban tourism experiences are offered. |
| Ordinary city restaurants and cafes | Food and dining. Apply Urban or Cultural only when the corresponding tourism experience is part of the offering. |
| Amusement parks and themed attractions in cities | Entertainment activities and rides. Apply Urban when a substantive city tourism experience is also offered. |
| Wax, illusion and interactive entertainment museums | Recreation and entertainment. Apply Cultural when substantive artistic, historical or cultural interpretation is offered. |
| Heritage-branded hotels | Accommodation with historic branding. Identify whether visitors can actually engage with heritage. |
| Historic-branded markets and restaurants | Shopping and cuisine. Identify whether customers can engage with cultural traditions or historical interpretation. |

Review candidate examples against all eight categories. A negative example for Urban & City or Cultural & Heritage may still correctly belong to Accommodation, Culinary, Theme Parks or another tourism category.

## 4. Labeling standard to apply

| Situation | Urban & City | Cultural & Heritage |
|---|---|---|
| City hotel with routine room and meeting services | 0 unless it provides a substantive urban tourism experience. | 0 unless cultural or heritage activities are provided. |
| Shopping destination or city sightseeing tour | 1 when the city-related visitor experience is central. | 1 if meaningful cultural interpretation or cultural activities also occur. |
| Traditional market with guided market exploration and cultural demonstrations | 1 for the urban market experience. | 1 for the cultural demonstrations and traditions. |
| Heritage museum in a city | 1 if guests also experience curated urban tourism activities. | 1 for the historical or cultural experience. |
| Historic hotel offering guided museum tours on site | 1 if urban sightseeing is substantively included. | 1 for the heritage experience. Accommodation may also apply. |
| Urban theme park | 1 if a meaningful urban tourism experience is present. | 1 if cultural or historical interpretation is substantive. Theme Parks may also apply. |

Apply the existing category definitions in [docs/model.md](model.md) consistently across all businesses. Geographic location, a business name and nearby tourist attractions provide context. Label decisions should be supported by the business offerings and experiences available to guests.

For uncertain or overlapping records, record the specific information supporting each positive label. Use a second reviewer for ambiguous decisions and resolve disagreements before training.

## 5. Business description quality

For each new business record, complete the existing dataset fields according to the following guidance.

| Existing field | Required content |
|---|---|
| Business name | Official or commonly recognized name of the establishment. |
| Business type | Specific type of business or attraction. |
| Location (city / municipality) | City or municipality where the business operates. |
| What products, activities, or services do you offer? | Concrete products, tours, services and activities available to visitors. |
| What can guests actually experience during a visit? | Actual activities and experiences that guests can participate in or observe. |
| What facilities, resources, or notable features do you have? | Relevant facilities, attractions, physical features and resources. |
| Website Links | Available official website or credible source used to verify details, where provided. |
| Eight binary label columns | Reviewed values of 0 or 1 for every category. |
| Split | `train` for newly collected records. |

Use truthful, naturally worded descriptions. Include specific visitor activities and features, especially when they support multiple labels. Keep descriptions concise while preserving distinguishing details. Verify offerings using available sources, avoid invented services and record the source in the dataset where possible.

Create one primary description per new business. An additional shorter description can be prepared for augmentation after label review. Maintain the same label vector and split assignment for every description variant of that business.

## 6. Review existing training records

- Review Urban & City and Cultural & Heritage positives, alongside difficult negatives in the neighboring categories identified above.
- Prioritize city hotels, business hotels, conventional restaurants, shopping destinations, entertainment museums, heritage accommodations and historic markets.
- Check whether the guest experience and services support each positive label.
- Review all labels when adding or removing a category, because the dataset supports multilabel classification.
- Examine repeated business identities and preserve genuinely useful description variants. Check names, aliases and business identities for duplicate or conflicting records.
- Maintain a separate annotation change log with business name, original labels, revised labels, supporting evidence, reviewer and reason for change.

## 7. Dataset completion checklist

| Requirement | Completion criterion |
|---|---|
| New business diversity | At least 100 new distinct training business identities, with the collection targets in section 3 used for guidance. |
| Label accuracy | Every new record reviewed against all eight category definitions. |
| Existing label review | Priority boundary cases reviewed and corrections documented. |
| Description completeness | Every required business detail and binary label field completed consistently. |
| Source quality | Offerings verified and source recorded when available. |
| Duplicate control | Related business names and description variants identified and kept in one split. |
| Split integrity | Existing validation and reserved test membership preserved, with no overlapping identities in new training data. |
| Dataset versioning | Save the revised dataset as `tourism-classification-enhanced-balanced-v3.csv` alongside the original Version 2 file. |
| Final audit | Report new row counts, unique business counts, per-label counts, single-label counts, multilabel combinations and annotation changes. |

Use the existing Version 2 validation benchmark for comparison. Preserve its original records and labels. If an independent audit establishes a genuine validation-label error, document it and maintain the original and reviewed versions separately. Reserve the test set for the final evaluation.

## References

- [Version 3 Model Improvement Plan](model_improvement_plan_v3.md)
- [Tourism category definitions](model.md)
- [Current Version 2 dataset](../dataset/tourism-classification-enhanced-balanced.csv)
