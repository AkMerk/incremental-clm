-- Retrieve detailed activity information for compounds active against human targets
SELECT
    -- Index
    activity_id,
    -- Compound structure
    cs.canonical_smiles AS smiles,
    -- Validity and comments
    potential_duplicate,
    data_validity_comment,
    -- Activity measurement details
    standard_type,
    standard_units,
    standard_value,
    standard_relation,
    -- References
    d.pubmed_id,
    d.doi,
    d.patent_id,
    -- Assay details
    a.assay_id AS chembl_aid,
    ass.description,
    ass.assay_type,
    d.title,
    d.abstract,
    activity_comment AS comments,
    -- Target and species
    t.pref_name AS target,
    ass.assay_tax_id AS species
FROM activities a
LEFT JOIN assays ass
    ON a.assay_id = ass.assay_id
LEFT JOIN docs d
    ON a.doc_id = d.doc_id
LEFT JOIN drug_mechanism dm
    ON a.record_id = dm.record_id
LEFT JOIN compound_structures cs
    ON a.molregno = cs.molregno
LEFT JOIN target_dictionary t
    ON ass.tid = t.tid
WHERE TRUE
{%- for condition, values, operator in [
    ("like", like, "LIKE"),
    ("notlike", notlike, "NOT LIKE")
] if values %}
    AND (
        {%- for item in values %}
            {%- if not loop.first %} OR {% endif -%}
            t.pref_name {{ operator }} '{{ item }}'
        {%- endfor %}
    )
{%- endfor %}
    -- Restrict to human targets
    AND t.tax_id = 9606;
