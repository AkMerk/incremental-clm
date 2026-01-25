"""Functions for encoding and tokenizing text data for the CLM."""

from __future__ import annotations

import re
from functools import partial
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Callable, Iterable, Sequence

    from ift.external.lstm_clm.vocab.proto import Int32Array, StrArray


WHITESPACE = re.compile(r"\s")
"""Regex pattern for whitespace"""

REGEX_PATTERNS: dict[bool | None, SplitProto] = {
    True: re.compile(r"(Br|Cl|se|Se|Si|si|@@)"),
    False: re.compile(r"(\[[^]]*\]|%\\d{2}|Br|Cl|@@)"),
    None: WHITESPACE,
}
"""Regex patterns for tokenization

- True: Keep Br, Cl, se, Se, Si, si, @@ together
- False: Keep Br, Cl, @@, %{number} and everything in [] together
- None: Split character-wise
"""


class SplitProto(Protocol):
    """Protocol for splitting a string for tokenization.

    Main implementation is `re.Pattern`.
    Custom implementation needs a `split` method
    which seperates tokens that should
    be kept together from parts that
    should be split character-wise.
    The tokens should be in every second
    position.

    Example:
        >>> splitter = re.compile("(Br|Cl|se|Se|Si|si|@@)")
        >>> splitter.split("BrCCCCl")
        ["Br", "CCC", "Cl"]
        >>> splitter.split("CCCClCCC")
        ["", "CCC, "Cl", "CCC"]
    """

    def split(self, x: str) -> Iterable[str]:
        """Splits a string into tokens and characters.

        Args:
            x: String to split

        Returns:
            Iterable of tokens and characters
        """


def pad_tokens(
    tokens: Sequence[str],
    pad: str,
    max_len_model: int,
    right_pad: bool = True,
    assert_length: bool = False,
) -> list[str]:
    """Pads a tokenized string to a given length.

    Args:
        tokens: List of tokens.
        pad: Padding character.
        max_len_model: Maximum length of the model.
        right_pad: If True, pads to the right, else pads to the left.
        assert_length: If true, raises error on too long input.

    Returns:
        Padded list of tokenized strings.

    Raises:
        ValueError: If `assert_length` is true and number
            of tokens is larger than `max_len_model`.
    """
    if assert_length and len(tokens) > max_len_model:
        raise ValueError("Number of tokens too large")

    tokens = list(tokens[:max_len_model])
    padding_tokens = [pad] * (max_len_model - len(tokens))
    if right_pad:
        return tokens + padding_tokens
    return padding_tokens + tokens


def _unwrap_split(iterable: Iterable[str]) -> list[str]:
    """Unwraps a split string into a list of tokens.

    Args:
        iterable: Iterable to unwrap

    Returns:
        Unwrapped list of strings

    Example:
        >>> inputs = ['', 'TX', 'HMZ', 'TX', 'SW']
        >>> _unwrap_split(inputs)
        ... ['TX', 'H', 'M', 'Z', 'TX', 'S', 'W']
    """
    unwrapped: list[str] = []
    for i, x in enumerate(iterable):
        if i % 2 == 0:
            unwrapped.extend(x)
        else:
            unwrapped.append(x)
    return unwrapped


def tokenize_string(inputs: str, pattern: SplitProto, bos: str, eos: str | None) -> list[str]:
    """Splits a string into tokens. Encloses them with BOS and EOS tokens, if present.

    Args:
        inputs: String to split.
        pattern: Pattern to split by (e.g. regex pattern).
            Every second element is a token.
            Every other element is character-wise split.
        bos: Start token.
        eos: End token. Optional.

    Returns:
        List of tokens.

    Raises:
        ValueError: If input contains whitespace.
    """
    if WHITESPACE.search(inputs):
        raise ValueError("Input contains whitespace")

    splitted = pattern.split(inputs)
    tokens: list[str] = [bos, *_unwrap_split(splitted)]

    if eos is not None:
        tokens.append(eos)

    return tokens


def encode_single(
    tokens: Sequence[str], encode_map: dict[str, int], unk: str | None = None
) -> list[int]:
    """Encodes a single padded token sequence to integers using a vocabulary.

    Args:
        tokens: List of padded tokens to encode.
        encode_map: Mapping from tokens to indices.
        unk: Unknown character. If None, raises error on unknown characters.

    Returns:
        Encoded list of tokens as list of ints.

    Raises:
         KeyError: if a token is unknown and `unk` is `None`
    """
    if unk is None:
        try:
            return [encode_map[x] for x in tokens]
        except KeyError as e:
            raise KeyError(f"Unknown token: {e}") from e

    unk_ix = encode_map[unk]
    return [encode_map.get(x, unk_ix) for x in tokens]


def encode_multi(
    inputs: Sequence[Sequence[str]] | StrArray, encode_map: dict[str, int], unk: str | None = None
) -> Int32Array:
    """Encodes a list of padded token sequences to integers using a vocabulary.

    Args:
        inputs: Tokenized and padded inputs for encoding. [Batch, Length] {str}
        encode_map: Mapping from tokens to indices.
        unk: Unknown character. Defaults to None.

    Returns:
        Encoded list of strings as int array.
    """
    return np.array([encode_single(x, encode_map, unk) for x in inputs], dtype=np.int32)


def build_tokenize_func(
    bos: str, eos: str | None, pattern: SplitProto
) -> Callable[[str], list[str]]:
    """Builds a tokenization function.

    Args:
        bos: Beginning of sentence token.
        eos: End of sentence token. If None, no end token is added.
        pattern: Pattern to split by (e.g. regex pattern)

    Returns:
        Tokenization function.
    """
    return partial(tokenize_string, pattern=pattern, bos=bos, eos=eos)


def build_pad_func(
    max_len_model: int, pad: str, right_pad: bool = True, assert_length: bool = False
) -> Callable[[list[str]], list[str]]:
    """Builds a padding function.

    Args:
        max_len_model: Maximum length of the model.
        pad: Padding character.
        right_pad: If True, pads to the right, else pads to the left.
        assert_length: If true, raises error instead of cutting. Defaults to False.

    Returns:
        Padding function.
    """
    # Set tokens to max_len_model # TODO: Might be causing problems
    return partial(
        pad_tokens,
        pad=pad,
        max_len_model=max_len_model,
        right_pad=right_pad,
        assert_length=assert_length,
    )


def build_encode_func(
    encode_map: dict[str, int], unk: str | None
) -> Callable[[Sequence[Sequence[str] | StrArray]], Int32Array]:
    """Builds an encoding function.

    Args:
        encode_map: Token to index mapping.
        unk: Unknown token.

    Returns:
        Encoding function.
    """
    return partial(encode_multi, encode_map=encode_map, unk=unk)


def encode_data(
    inputs: Sequence[str] | StrArray,
    tokenize_func: Callable[[str], list[str]],
    pad_func: Callable[[list[str]], list[str]],
    encode_func: Callable[[Sequence[Sequence[str] | StrArray]], Int32Array],
    max_len_model: int | None = None,
) -> Int32Array:
    """Encodes strings to integers using defined tokenization, padding and encoding.

    Args:
        inputs: List of strings. [Batch] {str}
        tokenize_func: Tokenization function.
            Takes a single string and returns a list of tokens.
        pad_func: Padding function.
            Takes a list of tokens and returns a padded list of tokens.
        encode_func: Encoding function.
            Takes a list of padded tokens and returns an encoded list of tokens.
        max_len_model: Maximum length of the model.
            If set and any input is longer, an error is raised.

    Returns:
        Encoded SMILES strings

    Raises:
        ValueError: If `max_len_model` is set
            and any input is longer than `max_len_model`.
    """
    tokens = [tokenize_func(x) for x in inputs]

    if max_len_model is not None and (real_max := max(len(x) for x in tokens)) > max_len_model:
        raise ValueError(f"Max len of {real_max} is greater than max_len_model of {max_len_model}")

    padded_tokens = [pad_func(single_tokens) for single_tokens in tokens]

    return encode_func(padded_tokens)


def build_full_encode_func(
    encode_map: dict[str, int],
    pad: str,
    bos: str,
    eos: str | None,
    unk: str | None,
    pattern: SplitProto,
    max_len: int,
    right_pad: bool = True,
    assert_length: bool = False,
) -> Callable[[Sequence[str]], Int32Array]:
    """Builds a complete encode function.

    Args:
        encode_map: Token to index mapping.
        pad: Padding character.
        bos: Beginning of sentence token.
        eos: End of sentence token. If None, no end token is added.
        unk: Unknown token.
        pattern: Pattern to split by (e.g. regex pattern)
        max_len: Maximum length of the model.
        right_pad: If True, pads to the right, else pads to the left.
        assert_length: If true, raises error instead of cutting. Defaults to False.

    Returns:
        A function that encodes, pads, and tokenizes the input sequences.
    """
    tokenize_func = build_tokenize_func(bos, eos, pattern)

    max_len_model = max_len + (2 if eos is not None else 1)

    pad_func = build_pad_func(max_len_model, pad, right_pad, assert_length)
    encode_func = build_encode_func(encode_map, unk)

    return partial(
        encode_data,
        tokenize_func=tokenize_func,
        pad_func=pad_func,
        encode_func=encode_func,
        max_len_model=max_len_model if assert_length else None,
    )


__all__ = [
    "REGEX_PATTERNS",
    "build_full_encode_func",
    "build_pad_func",
    "build_tokenize_func",
    "encode_data",
    "encode_multi",
    "encode_single",
    "pad_tokens",
    "tokenize_string",
]
