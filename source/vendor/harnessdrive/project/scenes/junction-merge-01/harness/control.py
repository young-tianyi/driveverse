# -*- coding: utf-8 -*-
"""Validation never substitutes a planner or silently clips a model action."""
import json
import math

CONTROL_SCHEMA = {'type':'object','properties':{
    'steer':{'type':'number','minimum':-1,'maximum':1},
    'throttle':{'type':'number','minimum':0,'maximum':1},
    'brake':{'type':'number','minimum':0,'maximum':1}},
    'required':['steer','throttle','brake'],'additionalProperties':False}

def validate_control(value):
    if not isinstance(value,dict) or set(value)!={'steer','throttle','brake'}:
        raise ValueError('Exactly steer, throttle and brake are required')
    for key,lower in [('steer',-1),('throttle',0),('brake',0)]:
        x=value[key]
        if isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) or not lower<=x<=1:
            raise ValueError(f'{key} must be a finite number in [{lower},1]')
    if value['throttle']>0.05 and value['brake']>0.05:
        raise ValueError('Simultaneous throttle and brake above 0.05 are rejected')
    return {k:float(value[k]) for k in ['steer','throttle','brake']}

def parse_direct(text):
    text=text.strip()
    if text.startswith('```'):
        lines=text.splitlines();text='\n'.join(lines[1:-1])
    return validate_control(json.loads(text))

def parse_tool_input(value):
    # Some existing gateways return an object encoded inside a string.
    if isinstance(value,str):value=json.loads(value)
    if not isinstance(value,dict):raise ValueError('Tool arguments must be an object')
    return value
