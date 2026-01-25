-- Retrieve the canonical SMILES for compounds active against human targets
SELECT cs.canonical_smiles
FROM (
    activities ac
    JOIN compound_structures cs
        ON ac.molregno = cs.molregno
    JOIN assays a
        ON a.assay_id = ac.assay_id
)
WHERE tid IN (
    -- Select target IDs (tid) associated with human targets (tax_id = 9606)
    SELECT tid
    FROM target_dictionary
    WHERE TRUE
    {%- for condition, values, operator in [
        ("like", like, "LIKE"),
        ("notlike", notlike, "NOT LIKE")
    ] if values %}
        AND (
            {%- for item in values %}
                {%- if not loop.first %} OR {% endif -%}
                pref_name {{ operator }} '{{ item }}'
            {%- endfor %}
        )
    {%- endfor %}
        AND tax_id = 9606
);
