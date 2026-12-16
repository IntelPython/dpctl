{% for section, _ in sections.items() %}
{% for category, val in definitions.items() if category in sections[section] %}
{% if category == "breaking" %}

**NOTE**: This release contains breaking changes:

{% else %}

### {{ definitions[category]['name'] }}
{% endif %}
{% for text, values in sections[section][category].items() %}
* {{ text }}{% if values %} {{ values | join(", ") }}{% endif %}

{% endfor %}
{% endfor %}
{% endfor %}
{{ "\n" }}
