"""Download helper for ChEMBL, BindingDB, and other datasets."""

from __future__ import annotations

import logging
import os
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias

import doctyper
from tqdm import tqdm

from ift.constants import DEFAULT_N_JOBS
from ift.external.chem_tools import auto_parallel, mol_from_smi, mol_to_smi
from ift.external.chem_tools.filters import choose_largest_fragment, remove_salts, remove_stereo
from ift.external.simple_dl import DownloadInfo, download_available, single_column_to_csv_zst
from ift.external.simple_io import write_lines
from ift.external.simple_io.colored_handler import add_colored_handler
from ift.external.simple_io.df import convert_mysql_dump_to_duckdb, convert_sqlite_to_duckdb
from ift.utils import get_workspace

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from ift._types import StrPath
logger = logging.getLogger(__name__)


# Not available Literal["bindingdb_202401"]
DownloadKeyT: TypeAlias = Literal[
    # "bindingdb_202505",
    "bindingdb_202508",
    "chembl_32",
    "chembl_32_compounds",
    # "chembl_33",
    # "chembl_33_compounds",
    # "chembl_34",
    # "chembl_34_compounds",
    # "chembl_35",
    # "chembl_35_compounds",
    "surechembl_20141001_1",
    "surechembl_20141001_2",
    "surechembl_20150101",
    "surechembl_20150401",
    "surechembl_20150701",
    "surechembl_20151001",
    "surechembl_20160101",
    "surechembl_20160401",
    "surechembl_20160701",
    "surechembl_20161001",
    "surechembl_20170101",
    "surechembl_20170401",
    "surechembl_20170701",
    "surechembl_20171001",
    "surechembl_20180101",
    "surechembl_20180401",
    "surechembl_20180701",
    "surechembl_20181001",
    "surechembl_20190101",
    "surechembl_20190401",
    "surechembl_20190701",
    "surechembl_20191001",
    "surechembl_20200101",
    "surechembl_20200401",
    "surechembl_20200701",
    "surechembl_20201001",
    "surechembl_20210101",
    "surechembl_20210401",
    "surechembl_20210701",
    "surechembl_20211001",
    "surechembl_20220101",
    "surechembl_20220401",
    "surechembl_20220701",
    "surechembl_20221001",
    "surechembl_20230101",
    "surechembl_20230401",
    "surechembl_20230701",
    "surechembl_20231001",
    "surechembl_20240101",
    #  "surechembl_20250515",
]
# DOWNLOAD_KEYS = list(get_args(DownloadKeyT))

# ruff: noqa: ERA001
AVAILABLE_DOWNLOADS: dict[DownloadKeyT, DownloadInfo] = {
    # BindingDB are not kept available for download, so we use always have to update this
    # section to download the latest version.
    # "bindingdb_202505": DownloadInfo(
    #     target="bindingdb.duckdb",
    #     url="https://www.bindingdb.org/rwd/bind/BDB-mySQL_All_202505_dmp.zip",
    #     sha256="c4a79bca615b15f6066f119ef5385606352b48676f6179b984852e30b09f81c5",
    #     extract="BDB-mySQL_All_202505.dmp",
    #     segments=5,
    #     callback=partial(convert_mysql_dump_to_duckdb, repl=["s/`phontext/`phontext`/g"]),
    # ),
    "bindingdb_202508": DownloadInfo(
        target="bindingdb_202508.duckdb",
        url="https://www.bindingdb.org/rwd/bind/BDB-mySQL_All_202508_dmp.zip",
        sha256="6f5d2152926b7378b505ec83d175b03980b56c385335c2e0dbfd98f7f6889338",
        extract="BDB-mySQL_All_202508.dmp",
        segments=5,
        callback=partial(convert_mysql_dump_to_duckdb, repl=["s/`phontext/`phontext`/g"]),
    ),
    "chembl_32": DownloadInfo(
        target="chembl_32.duckdb",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_32/chembl_32_sqlite.tar.gz",
        sha256="03c88a1d5bff5833145d17d4edc8515599a71a94c53f34d08e49ce6d30fc0d39",
        extract="chembl_32/chembl_32_sqlite/chembl_32.db",
        segments=5,
        callback=convert_sqlite_to_duckdb,
    ),
    "chembl_32_compounds": DownloadInfo(
        target="chembl_32_compounds.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_32/chembl_32_chemreps.txt.gz",
        sha256="4f6f8b5c9203ce88ecc64e89a7f4cc3de12857dd9da890ae2732ee7e306745fc",
        callback=partial(single_column_to_csv_zst, column="canonical_smiles"),
    ),
    # "chembl_33": DownloadInfo(
    #     target="chembl_33.duckdb",
    #     url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_33/chembl_33_sqlite.tar.gz",
    #     sha256="4e14ace2dc3696cd414c25cbf2370a618fd5ac028713b877725c8ae308e86e8b",
    #     extract="chembl_33/chembl_33_sqlite/chembl_33.db",
    #     segments=5,
    #     callback=convert_sqlite_to_duckdb,
    # ),
    # "chembl_33_compounds": DownloadInfo(
    #     target="chembl_33_compounds.csv.zst",
    #     url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_33/chembl_33_chemreps.txt.gz",
    #     sha256="a39d2c2b32b950f26f3c9b721e20ccc08f784723ba6fc7d13585cc8129bfcac1",
    #     callback=partial(single_column_to_csv_zst, column="canonical_smiles"),
    # ),
    # "chembl_34": DownloadInfo(
    #     target="chembl_34.duckdb",
    #     url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_34/chembl_34_sqlite.tar.gz",
    #     sha256="7d40409e4f31440674a79e26db628015e82b85b056a7d8234efe9c95b6cbd8e7",
    #     extract="chembl_34/chembl_34_sqlite/chembl_34.db",
    #     segments=5,
    #     callback=convert_sqlite_to_duckdb,
    # ),
    # "chembl_34_compounds": DownloadInfo(
    #     target="chembl_34_compounds.csv.zst",
    #     url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_34/chembl_34_chemreps.txt.gz",
    #     sha256="7bcdcdc81103f03ed0e2c474ddb3c8faa2714a97af6e5356664b792011a9e160",
    #     callback=partial(single_column_to_csv_zst, column="canonical_smiles"),
    # ),
    # "chembl_35": DownloadInfo(
    #     target="chembl_35.duckdb",
    #     url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_35_sqlite.tar.gz",
    #     sha256="381842aae142bf68b035f8d1aba94dfb715ad5d979640f16186b0f9d44fa5320",
    #     extract="chembl_35/chembl_35_sqlite/chembl_35.db",
    #     segments=5,
    #     callback=convert_sqlite_to_duckdb,
    # ),
    # "chembl_35_compounds": DownloadInfo(
    #     target="chembl_35_compounds.csv.zst",
    #     url="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_35/chembl_35_chemreps.txt.gz",
    #     sha256="bb7835f5cd7ce2d7206d4e4596bc58bf0108eb1e1ac159e00ff0c120b9cc3f64",
    #     callback=partial(single_column_to_csv_zst, column="canonical_smiles"),
    # ),
    "surechembl_20141001_1": DownloadInfo(
        target="surechembl_20141001_1.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20141001_1.txt.gz",
        sha256="ed4ad6885037fba1970fadf90a5d83294a2379b9c2a2442ab719a2a94412dc06",
        segments=3,
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20141001_2": DownloadInfo(
        target="surechembl_20141001_2.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20141001_2.txt.gz",
        sha256="dcc52337a9a651fdefe7b5654bf96fdc0d4e2f25fe17332694a65eb56d4a4b40",
        segments=3,
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20150101": DownloadInfo(
        target="surechembl_20150101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20150101_3.txt.gz",
        sha256="a69893429cf8f4f2c8ef7fafe99e33316bb9ea0f7ff73780959f70ad73eb3a44",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20150401": DownloadInfo(
        target="surechembl_20150401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20150401_4.txt.gz",
        sha256="8b8558337b6847e0f790409295c05e4fa3ee31478b788f4034370c67517ad76d",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20150701": DownloadInfo(
        target="surechembl_20150701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20150701_5.txt.gz",
        sha256="e0fb08b5d5813902c646930334ffceb334702406f687fb94dea16fa624a151b8",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20151001": DownloadInfo(
        target="surechembl_20151001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20151001_6.txt.gz",
        sha256="2c32c8f7506f8a7a9a5b2b10bb0a3eecad870e19a46bf3aba1e80d8ba673ace8",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20160101": DownloadInfo(
        target="surechembl_20160101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20160101_7.txt.gz",
        sha256="9866fc9c7c13bc6135c1662d2288c7f49f57b706ae36db18de402f6da9e62801",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20160401": DownloadInfo(
        target="surechembl_20160401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20160401_8.txt.gz",
        sha256="30507c5423f4f243129726147f16d03e9f3ed8755e27330d806b9d6dfdf98251",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20160701": DownloadInfo(
        target="surechembl_20160701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20160701_9.txt.gz",
        sha256="1ed830014a19e485cfc586a173a9c1ca16681c81f5b88cb4b3f489e422cd0c9d",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20161001": DownloadInfo(
        target="surechembl_20161001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20161001_10.txt.gz",
        sha256="d50305fc0ab94bb3fce187ea311d7b2b749e02cdf3709c891597d970772dae94",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20170101": DownloadInfo(
        target="surechembl_20170101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20170101_11.txt.gz",
        sha256="1d07ba9575b7e2300111a494844239cb668832c50604ec423fed3194372b0411",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20170401": DownloadInfo(
        target="surechembl_20170401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20170401_12.txt.gz",
        sha256="d401fa0c317b6d423a3cba78d5a140e70d9e999cf05b73fc487d93bd41bf9077",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20170701": DownloadInfo(
        target="surechembl_20170701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20170701_13.txt.gz",
        sha256="7b0ca84f58565b495d8c2f01cbaff6c3b70d9cc45f9be5f5631ee71d3cfc1df9",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20171001": DownloadInfo(
        target="surechembl_20171001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20171001_14.txt.gz",
        sha256="440c6372998aa286d22185a38c130eedc8f740ac8f2e2702aeea4de8b81020f7",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20180101": DownloadInfo(
        target="surechembl_20180101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20180101_15.txt.gz",
        sha256="6be14091526314bf8c23fe81fa28ca99ef8ba4b1ded22d7038063169e8933ada",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20180401": DownloadInfo(
        target="surechembl_20180401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20180401_16.txt.gz",
        sha256="bfd2af0fd28810b35d9388f30ab30ef4a11bc5c975cc39e05b518dbe02ebe3a6",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20180701": DownloadInfo(
        target="surechembl_20180701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20180701_17.txt.gz",
        sha256="78d16ffa5e2e167bf40d4f1aebca1b8810e11b0be2ce78d62d66da2a3734773e",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20181001": DownloadInfo(
        target="surechembl_20181001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20181001_18.txt.gz",
        sha256="9054170eb44ed5a7abcd919a5855e397e050f185f772cca604826dc79b10d7ef",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20190101": DownloadInfo(
        target="surechembl_20190101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20190101_19.txt.gz",
        sha256="77d564239b049d053fe8e7ede9235b8cdc7fdd9cb3118164c6a9f8f97d08efd1",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20190401": DownloadInfo(
        target="surechembl_20190401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20190401_20.txt.gz",
        sha256="aab6b7ce67ec9f9f45180f33f63dc9e2ddb21d8af0c3b41d176dc9d5288c9b3e",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20190701": DownloadInfo(
        target="surechembl_20190701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20190701_21.txt.gz",
        sha256="1ce627566740a71ae097d944e8f3bb6ea383c9d5c8a41877908bb9a52225e5c7",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20191001": DownloadInfo(
        target="surechembl_20191001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20191001_22.txt.gz",
        sha256="7ff0f03d949db3822e73980fff08bdd6d73521504f33097afb83bc5d384f3a35",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20200101": DownloadInfo(
        target="surechembl_20200101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20200101_23.txt.gz",
        sha256="0d9b57b18203a9dc29efbb3940b21dd69bcdabba86ea572ce0253aa8ae08d1a6",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20200401": DownloadInfo(
        target="surechembl_20200401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20200401_24.txt.gz",
        sha256="0c40eddbc635d39a7e41733a3d640f0dd67a736ee87d11151623c6fa4b7ce758",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20200701": DownloadInfo(
        target="surechembl_20200701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20200701_25.txt.gz",
        sha256="a7aab3b353f652e3283d1fbe2cc5ce5153de3e0a4467a279bb8d73b5d91bb70d",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20201001": DownloadInfo(
        target="surechembl_20201001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20201001_26.txt.gz",
        sha256="a85c76bc26caa1f2658f6651e0c7bdc6efefcb8b679be0155f515517a9471a4f",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20210101": DownloadInfo(
        target="surechembl_20210101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20210101_27.txt.gz",
        sha256="5863d8b524878219925f68df082533c62619e31f58136a78dba517d641075063",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20210401": DownloadInfo(
        target="surechembl_20210401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20210401_28.txt.gz",
        sha256="c8b31bd30279b18f5310fb9da9daa5448a4c9b9c4ab2c81c5f133dc2db407681",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20210701": DownloadInfo(
        target="surechembl_20210701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20210701_29.txt.gz",
        sha256="9f6dac0baf478cb90f9b2419b7073f1d78b713b6361405ebb94155f39ebcf756",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20211001": DownloadInfo(
        target="surechembl_20211001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20211001_30.txt.gz",
        sha256="70e359f67fb8f175555be3e22678e3484ec7986aacfa45577bd9c788ca270d43",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20220101": DownloadInfo(
        target="surechembl_20220101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20220101_31.txt.gz",
        sha256="4969a43625126eae439a08f360bf6aaff6885645de92ebd7dee0dea1654fe8c9",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20220401": DownloadInfo(
        target="surechembl_20220401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20220401_32.txt.gz",
        sha256="bda25667cfd5d0c87093a927583d8b9b3a0c7f5838eba82f75217d4888b26d84",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20220701": DownloadInfo(
        target="surechembl_20220701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20220701_33.txt.gz",
        sha256="21bf6043d938074a8c415e111704de1acb2133e4964b11e85a698c0364a2ea50",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20221001": DownloadInfo(
        target="surechembl_20221001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20221001_34.txt.gz",
        sha256="3eaf16a712346763bc1f6c8a8469f4962aa0ec2dbd236d748a1cbe9f1994d8cd",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20230101": DownloadInfo(
        target="surechembl_20230101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20230101_35.txt.gz",
        sha256="19dff122b610271b9e37068ae342bc6558d7c4bc0d29c7f0285a94f7634ce340",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20230401": DownloadInfo(
        target="surechembl_20230401.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20230401_36.txt.gz",
        sha256="ced5afdb2aa57bd426b59850e682c8162b281929b9b7ca7d747badb9516a355e",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20230701": DownloadInfo(
        target="surechembl_20230701.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20230701_37.txt.gz",
        sha256="572ac413d5f46e73fda06f49e172406d8445630bbee4d180a9e2db48b2e23b7f",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20231001": DownloadInfo(
        target="surechembl_20231001.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20231001_38.txt.gz",
        sha256="c9cc996fa06482d31e4249c31ea7c9b2deae82e34133a97ea5b84e1420a39b30",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    "surechembl_20240101": DownloadInfo(
        target="surechembl_20240101.csv.zst",
        url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/data/SureChEMBL_20240101_39.txt.gz",
        sha256="c201e5da456c62dca7570351209f5fd9abb2b87d47a9f92bead408f0bdf9e858",
        callback=partial(single_column_to_csv_zst, column="SMILES"),
    ),
    # "surechembl_20250515": DownloadInfo(
    #     target="surechembl.csv.zst",
    #     url="https://ftp.ebi.ac.uk/pub/databases/chembl/SureChEMBL/bulk_data/2025-05-15/compounds.parquet",
    #     sha256="1aa1ae43c74ef74e894cd6a10685b43617661bbef365e083e0334d468a72817b",
    #     file_name="surechembl_20250515.parquet",
    #     segments=5,
    #     callback=partial(single_column_to_csv_zst, column="smiles"),
    # ),
}


class DownloadedFiles(NamedTuple):
    """Paths to the downloaded files."""

    chembl_db: Path | None
    """Path to the ChEMBL SQLite database."""
    bindingdb_db: Path | None
    """Path to the ChEMBL SQLite database."""
    chembl_compounds: Path | None
    """Path to chembl compounds."""
    surechembl_compounds: Path | None
    """Path to surechembl compounds."""


def _fast_clean(smis: Sequence[str]) -> list[str]:
    """Cleans and standardizes a sequence of SMILES strings."""
    poss_mols = [mol_from_smi(smi, False) for smi in smis]
    mols = [mol for mol in poss_mols if mol]
    mols = [remove_stereo(mol) for mol in mols]
    mols = [remove_salts(mol) for mol in mols]
    poss_mols = [choose_largest_fragment(mol) for mol in mols]
    mols = [mol for mol in poss_mols if mol and mol.GetNumAtoms() > 0]
    return [mol_to_smi(mol, isomeric=False) for mol in mols]


def clean_smis(
    save_path: StrPath, smis: Sequence[str], n_jobs: int, chunk_size: int = 2000
) -> None:
    """Cleans SMILES strings in parallel chunks and saves the unique results.

    This function performs the following operations:
        1. Parses SMILES strings into RDKit molecules.
        2. Removes stereochemistry information.
        3. Removes salt components.
        4. Chooses the largest fragment of the molecule.
        5. Converts the molecule back to a canonical, non-isomeric SMILES string.

    Args:
        save_path: Path to store the cleaned SMILES strings.
        smis: Raw SMILES strings.
        n_jobs: Number of parallel jobs to use for cleaning.
        chunk_size: Number of SMILES per chunk.
    """
    chunks = [smis[chunk : chunk + chunk_size] for chunk in range(0, len(smis), chunk_size)]

    chunked_smis = auto_parallel(_fast_clean, chunks, n_jobs, verbose=1)

    unique_cans = {x for sublist in chunked_smis for x in sublist}

    write_lines(save_path, list(unique_cans))


def clean_callback(target: StrPath, paths: StrPath | Sequence[StrPath], n_jobs: int) -> None:
    """Clean the downloaded SMILES."""
    import polars as pl

    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    sure_paths = [Path(p) for p in paths]

    joined_df = pl.concat([pl.read_csv(p) for p in sure_paths])
    clean_smis(target, list(joined_df[:, 0]), n_jobs)

    for path in tqdm(sure_paths, desc="Removing raw files"):
        path.unlink()


def download_cli(  # noqa: C901
    keys: list[
        Literal["chembl_db", "binding_db", "chembl_compounds", "surechembl_compounds", "all"]
    ],
    n_jobs: int = DEFAULT_N_JOBS,
) -> None:
    """Download ChEMBL files.

    ChEMBL and BindingDB databases are converted to DuckDB files.
    ChEMBL and SureChEMBL compound lists are converted to CSV files with a single column of SMILES
    and compressed with ZStandard.
    """
    workspace = get_workspace()
    downloads_dir = workspace / "downloads"
    downloads_dir.mkdir(exist_ok=True)
    chembl_compounds = downloads_dir / "chembl_compounds.csv.zst"
    surechembl_compounds = downloads_dir / "surechembl_compounds.csv.zst"

    callbacks: list[Callable[[], None]] = []

    selected: list[DownloadKeyT] = []
    if "all" in keys:
        keys = ["chembl_db", "binding_db", "chembl_compounds", "surechembl_compounds"]
        logger.info("Downloading all files.")

    for key in set(keys):
        if key == "chembl_db":
            selected.append("chembl_32")
        elif key == "binding_db":
            logger.warning(
                "BindingDB mirror is not very reliable."
                " Prefer to download it manually from"
                " https://www.bindingdb.org/rwd/bind/BDB-mySQL_All_202508_dmp.zip"
                " to the downloads directory or exclude it from the download."
            )
            selected.append("bindingdb_202508")
        elif key == "chembl_compounds":
            value = AVAILABLE_DOWNLOADS["chembl_32_compounds"]

            if chembl_compounds.exists():
                (downloads_dir / value.target).unlink(missing_ok=True)
                logger.info("ChEMBL compounds finished, skipping...")
                continue
            selected.append("chembl_32_compounds")
            callbacks.append(
                partial(clean_callback, chembl_compounds, downloads_dir / value.target, n_jobs)
            )
        elif key == "surechembl_compounds":
            surechembl_only = {
                key: value
                for key, value in AVAILABLE_DOWNLOADS.items()
                if key.startswith("surechembl")
            }
            files = [downloads_dir / v.target for v in surechembl_only.values()]
            if surechembl_compounds.exists():
                for file in files:
                    file.unlink(missing_ok=True)
                logger.info("SureChEMBL compounds finished, skipping...")
                continue

            selected.extend(surechembl_only)
            callbacks.append(partial(clean_callback, surechembl_compounds, files, n_jobs))
        else:
            raise RuntimeError("unexpected key")
    download_available(downloads_dir, selected, AVAILABLE_DOWNLOADS)

    for cb in tqdm(callbacks, desc="Running callbacks"):
        cb()


def get_files() -> DownloadedFiles:
    """Get the paths of the existing downloaded files."""
    workspace = get_workspace()
    return DownloadedFiles(
        *(
            full_path if (full_path := workspace / "downloads" / x).exists() else None
            for x in (
                AVAILABLE_DOWNLOADS["chembl_32"].target,
                AVAILABLE_DOWNLOADS["bindingdb_202508"].target,
                "chembl_compounds.csv.zst",
                "surechembl_compounds.csv.zst",
            )
        )
    )


if __name__ == "__main__":
    add_colored_handler(level=logging.INFO)
    app = doctyper.SlimTyper()
    app.command()(download_cli)
    app()

# 15:43:50 - 15:55:51
# chembl_compounds: 3:10
# surechembl_compounds: 33:21
