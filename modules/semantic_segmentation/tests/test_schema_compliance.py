from jsonschema import Draft7Validator

from modules.semantic_segmentation.src.module import SemanticSegmentationModule


def test_segmentation_schemas_are_valid_draft7() -> None:
    Draft7Validator.check_schema(SemanticSegmentationModule.input_schema)
    Draft7Validator.check_schema(SemanticSegmentationModule.output_schema)
    assert SemanticSegmentationModule.input_schema["additionalProperties"] is False
