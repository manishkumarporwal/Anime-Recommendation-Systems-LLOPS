import traceback


class CustomException(Exception):
    """
    Custom exception that wraps an original exception with a user-friendly message
    and preserves the original traceback for debugging.

    Args:
        message (str): High-level description of the error.
        original_exception (Exception): The caught exception that caused this error.
    """

    def __init__(self, message: str, original_exception: Exception = None):
        self.message = message
        self.original_exception = original_exception

        if original_exception:
            tb = traceback.format_exc()
            full_message = (
                f"{message}\n"
                f"Caused by: {type(original_exception).__name__}: {original_exception}\n"
                f"Traceback:\n{tb}"
            )
        else:
            full_message = message

        super().__init__(full_message)

    def __str__(self) -> str:
        return self.args[0]
