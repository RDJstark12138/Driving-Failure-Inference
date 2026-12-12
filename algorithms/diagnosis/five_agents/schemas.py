"""Structured outputs of the five roles."""
STRING = {'type': 'string'}
STRINGS = {'type': 'array', 'items': STRING}
SCENE_IDS = {'type': 'array', 'items': {'type': 'string', 'minLength': 1}}


def schema(properties):
    return {'type': 'object', 'properties': properties,
            'required': list(properties), 'additionalProperties': False}


FINDING = schema({
    'finding_id': STRING, 'title': STRING, 'plain_summary': STRING,
    'condition': STRING, 'interaction': STRING, 'response': STRING, 'outcome': STRING, 'assessment': STRING,
    'n': {'type': 'integer'}, 'failures': {'type': 'integer'},
    'supporting_scenes': SCENE_IDS, 'contrasting_scenes': SCENE_IDS,
    'mechanism': STRING,
})
SCHEMAS = {
    'supervisor': schema({'overall_assessment': STRING, 'strengths': STRINGS,
                          'priorities': STRINGS, 'investigation_summary': STRING,
                          'mechanism_scope': STRING}),
    'scene': schema({'summary': STRING, 'comparisons': STRINGS,
                     'successful_conditions': STRINGS, 'questions': STRINGS}),
    'behavior': schema({'summary': STRING, 'findings': {'type': 'array', 'items': FINDING},
                        'cross_scene_interpretation': STRING}),
    'case': schema({'summary': STRING, 'matches': {'type': 'array', 'items': schema({
        'finding_id': STRING, 'comparison': STRING})}}),
    'review': schema({'verdict': {'enum': ['approve', 'revise']},
                      'checks': STRINGS, 'corrections': STRINGS,
                      'interpretation_boundary': STRING}),
}
