from jsonschema import Draft7Validator

from modules.scene_classification.src.module import SceneClassificationModule


def test_scene_schemas_are_valid_draft7() -> None:
    Draft7Validator.check_schema(SceneClassificationModule.input_schema)
    Draft7Validator.check_schema(SceneClassificationModule.output_schema)
    assert SceneClassificationModule.input_schema["additionalProperties"] is False
