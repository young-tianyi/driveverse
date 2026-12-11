"""Schema helpers for Actor responses."""
import math


def obj(properties):
    return {'type': 'object', 'additionalProperties': False,
            'properties': properties, 'required': list(properties)}


def array(items):
    return {'type': 'array', 'items': items}


STRING = {'type': 'string'}


def validate_schema(instance, schema):
    # Exact subset used by this module, independent of optional packages.
    if 'enum' in schema and not any(type(instance) is type(v) and instance == v for v in schema['enum']):
        raise ValueError('schema enum mismatch')
    if schema.get('type') == 'object':
        if not isinstance(instance, dict):
            raise ValueError('schema requires an object')
        required = schema.get('required', [])
        if any(k not in instance for k in required):
            raise ValueError('schema object is missing a required field')
        if schema.get('additionalProperties') is False and set(instance)-set(schema.get('properties', {})):
            raise ValueError('schema object has an unknown field')
        for key, child in schema.get('properties', {}).items():
            if key in instance:
                validate_schema(instance[key], child)
    elif schema.get('type') == 'array':
        if not isinstance(instance, list):
            raise ValueError('schema requires an array')
        for value in instance:
            validate_schema(value, schema['items'])
    elif schema.get('type') == 'string' and not isinstance(instance, str):
        raise ValueError('schema requires a string')
    elif schema.get('type') == 'boolean' and not isinstance(instance, bool):
        raise ValueError('schema requires a boolean')
    elif schema.get('type') == 'number':
        if isinstance(instance, bool) or not isinstance(instance, (int, float)) or not math.isfinite(instance):
            raise ValueError('schema requires a finite number')
        if instance < schema.get('minimum', -math.inf) or instance > schema.get('maximum', math.inf):
            raise ValueError('schema number outside bounds')
