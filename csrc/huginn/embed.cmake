# SPDX-License-Identifier: Apache-2.0
file(READ "${OBJECT}" data HEX)
string(REGEX REPLACE "(..)" "0x\\1," bytes "${data}")
file(WRITE "${OBJECT}.inc" "alignas(64) static const unsigned char ${NAME}_image[] = {${bytes}};\n")
