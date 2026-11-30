"""
What a started llama.cpp server reports about itself, read from the JSON that `curl` fetched and piped in.

  curl -s <base>/props | python scripts/server_props_check.py props <model> <context>
  curl -s <base>/slots | python scripts/server_props_check.py slots

`props` prints which model, context and build the server holds and ends with status 0 when the model
name and the context are the ones given and the server has exactly one slot, and with status 1 when
they are not. `slots` prints the sampling settings the server applied to its last request.
"""
import json
import sys

SAMPLING_FIELDS = ('temperature', 'top_k', 'top_p', 'min_p', 'repeat_penalty', 'presence_penalty')


def check_props(model, context):
    """Print what the server holds and return whether it is this model at this context in one slot."""
    props = json.load(sys.stdin)
    server_context = props['default_generation_settings']['n_ctx']
    holds = props.get('model_alias') == model and server_context == int(context) and props.get('total_slots') == 1
    print('server holds', props.get('model_alias'), 'context', server_context, 'build', props.get('build_info'),
          'file', props.get('model_path', '').split('/')[-1])
    return holds


def show_slots():
    """Print the sampling settings of the first slot's last request."""
    params = json.load(sys.stdin)[0]['params']
    print('settings applied to the last judge request:', {key: params.get(key) for key in SAMPLING_FIELDS})


def main(arguments):
    """Run the check named by the first argument, with the rest as its arguments."""
    if arguments[:1] == ['props'] and len(arguments) == 3:
        sys.exit(0 if check_props(arguments[1], arguments[2]) else 1)
    if arguments == ['slots']:
        show_slots()
        return
    sys.exit(__doc__)


if __name__ == '__main__':
    main(sys.argv[1:])
