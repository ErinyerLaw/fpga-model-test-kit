#!/usr/bin/env bash
# Copy this file into the root of fpga-model-test-kit and run it with Bash.
set -euo pipefail

usage() {
    cat <<'EOF'
Формат запуска
  bash run_fpga_tests.sh                         Полные тесты CNV, ResNet-18 и YOLOv8n на CPU
  bash run_fpga_tests.sh --check-only            Только проверка инструментов
  bash run_fpga_tests.sh --smoke                 По 10 изображений на вариант модели
  bash run_fpga_tests.sh --vivado-url URL --accept-vivado-license
      Установка Vivado 2017 из полного Linux-архива .tar.gz при его отсутствии

Для WebDAV с авторизацией задай FPGA_NEXTCLOUD_USER. Пароль запросит загрузчик.
Для установки Vivado можно указать --vivado-edition 'НАЗВАНИЕ РЕДАКЦИИ'.
Архив, Vivado и кеши хранятся в .fpga-local. Python-пакеты хранятся в .venv.
Датасеты и результаты хранятся в datasets и test-results.
EOF
}

die() {
    printf 'Ошибка. %s\n' "$*" >&2
    exit 1
}

check_only=0
smoke=0
vivado_url=''
vivado_edition='Vivado System Edition'
accept_vivado_license=0
while (( $# )); do
    case "$1" in
        --check-only) check_only=1; shift ;;
        --smoke) smoke=1; shift ;;
        --vivado-url)
            [[ -n ${2:-} ]] || die 'Для --vivado-url нужен адрес архива.'
            vivado_url=$2; shift 2 ;;
        --vivado-edition)
            [[ -n ${2:-} ]] || die 'Для --vivado-edition нужно название редакции.'
            vivado_edition=$2; shift 2 ;;
        --accept-vivado-license) accept_vivado_license=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Неизвестный параметр $1. См. --help." ;;
    esac
done

repo=$(pwd -P)
[[ -f "$repo/run_tests.py" && -f "$repo/requirements.txt" && -f "$repo/SHA256SUMS" && -e "$repo/.git" ]] ||
    die 'Запусти скрипт из корня клонированного fpga-model-test-kit.'
[[ $(uname -s) == Linux ]] || die 'Скрипт рассчитан на Linux.'

local_dir="$repo/.fpga-local"
tools_dir="$local_dir/tools"
downloads="$local_dir/downloads"
vivado_dir="$local_dir/xilinx"
result_dir="$repo/test-results/full"
[[ $smoke == 0 ]] || result_dir="$repo/test-results/smoke"

have_python() {
    command -v python3.10 >/dev/null 2>&1 &&
        python3.10 -m ensurepip --version >/dev/null 2>&1 &&
        python3.10 -m venv --help >/dev/null 2>&1
}

have_git_lfs() {
    command -v git >/dev/null 2>&1 && git lfs version >/dev/null 2>&1
}

find_vivado_2017() {
    local binary version
    for binary in "$(command -v vivado || true)" \
        "$vivado_dir"/Vivado/2017.*/bin/vivado /opt/Xilinx/Vivado/2017.*/bin/vivado \
        /tools/Xilinx/Vivado/2017.*/bin/vivado /tools/Vivado/2017.*/bin/vivado \
        /usr/local/Xilinx/Vivado/2017.*/bin/vivado; do
        if [[ -x $binary ]] && version=$("$binary" -version 2>/dev/null) &&
            [[ $version =~ Vivado[[:space:]]v2017\.[0-9]+ ]]; then
            printf '%s\n' "$binary"
            return
        fi
    done
    return 1
}

# Reuse the local tool environment on subsequent invocations, including --check-only.
export PATH="$tools_dir/env/bin:$PATH"
printf 'Каталог тестов %s\n' "$repo"
uname -sm
df -h "$repo"
free -h
if have_python; then python3.10 --version; else printf 'Требуется Python 3.10 с venv и ensurepip.\n'; fi
if have_git_lfs; then git --version; git lfs version; else printf 'Требуется Git с Git LFS.\n'; fi
for utility in curl wget tar; do
    if ! command -v "$utility" >/dev/null 2>&1; then printf 'В PATH нет %s.\n' "$utility"; fi
done
vivado=$(find_vivado_2017 || true)
if [[ -n $vivado ]]; then
    printf 'Vivado 2017 найден по пути %s\n' "$vivado"
    vivado_bin=$(dirname -- "$vivado")
    for utility in xvlog xelab xsim; do
        if [[ ! -x $vivado_bin/$utility ]]; then
            printf 'По пути Vivado отсутствует %s.\n' "$utility"
        fi
    done
else
    printf 'Vivado 2017 не найден в PATH и стандартных каталогах.\n'
    if type module >/dev/null 2>&1; then module avail vivado 2>&1 || true; fi
fi
if (( check_only )); then exit 0; fi

mkdir -p "$tools_dir" "$downloads" "$local_dir/cache/pip" "$local_dir/tmp" "$result_dir"
if command -v flock >/dev/null 2>&1; then
    exec 9>"$local_dir/run.lock"
    flock -n 9 || die 'В этом клоне уже выполняется другой запуск скрипта.'
fi
export XDG_CACHE_HOME="$local_dir/cache"
export PIP_CACHE_DIR="$local_dir/cache/pip"
export TMPDIR="$local_dir/tmp"
export MAMBA_ROOT_PREFIX="$local_dir/cache/mamba"
export PYTHONPYCACHEPREFIX="$local_dir/cache/pycache"
export GIT_TERMINAL_PROMPT=1
exec > >(tee -a "$result_dir/launcher.log") 2>&1

download() {
    local url=$1 destination=$2 username=${3:-}
    local -a auth=()
    if [[ -s $destination ]]; then return; fi
    if command -v curl >/dev/null 2>&1; then
        if [[ -n $username ]]; then auth=(--user "$username"); fi
        curl --fail --location --retry 3 "${auth[@]}" --output "$destination.part" -- "$url" || return
    elif command -v wget >/dev/null 2>&1; then
        if [[ -n $username ]]; then auth=(--user "$username" --ask-password); fi
        wget --tries=3 "${auth[@]}" --output-document="$destination.part" -- "$url" || return
    else
        printf 'Для скачивания нужен curl или wget. Архив можно скопировать в .fpga-local/downloads.\n' >&2
        return 1
    fi
    mv -- "$destination.part" "$destination"
}

if ! have_python || ! have_git_lfs; then
    printf 'Устанавливаю Python 3.10, Git и Git LFS в %s.\n' "$tools_dir/env"
    mamba="$tools_dir/bin/micromamba"
    if [[ ! -x $mamba ]]; then
        case "$(uname -m)" in
            x86_64) platform=linux-64 ;;
            aarch64) platform=linux-aarch64 ;;
            ppc64le) platform=linux-ppc64le ;;
            *) die 'Для этой архитектуры укажи доступный Python 3.10, Git и Git LFS в PATH.' ;;
        esac
        mkdir -p -- "$(dirname -- "$mamba")"
        download "https://github.com/mamba-org/micromamba-releases/releases/latest/download/micromamba-$platform" "$mamba"
        chmod u+x -- "$mamba"
    fi
    "$mamba" --no-rc create -y -p "$tools_dir/env" -c conda-forge python=3.10 pip git git-lfs
    hash -r
fi
have_python || die 'Python 3.10 с рабочим venv недоступен.'
have_git_lfs || die 'Git LFS недоступен.'

install_vivado() {
    local archive="$downloads/vivado-2017.tar.gz" installer media="$local_dir/install-media"
    if [[ $(uname -m) != x86_64 ]]; then printf 'Vivado 2017 требует Linux x86_64.\n' >&2; return 1; fi
    download "$vivado_url" "$archive" "${FPGA_NEXTCLOUD_USER:-}" || return
    mkdir -p "$media" "$vivado_dir" || return
    tar -xzf "$archive" -C "$media" || return
    installer=$(find "$media" -maxdepth 3 -type f -name xsetup -print -quit) || return
    if [[ -z $installer ]]; then printf 'В распакованном архиве не найден xsetup.\n' >&2; return 1; fi
    (
        cd -- "$(dirname -- "$installer")" || exit 1
        ./xsetup --agree XilinxEULA,3rdPartyEULA,WebTalkTerms --batch Install \
            --edition "$vivado_edition" --location "$vivado_dir"
    )
}

vivado_status=0
if [[ -z $vivado && ( -n $vivado_url || ( $accept_vivado_license == 1 && -s $downloads/vivado-2017.tar.gz ) ) ]]; then
    (( accept_vivado_license )) || die 'После ознакомления с условиями Vivado укажи --accept-vivado-license.'
    if install_vivado && vivado=$(find_vivado_2017); then
        "$vivado" -version
    else
        vivado_status=1
        printf 'Установка Vivado 2017 не завершилась. Запускаю программные тесты на CPU.\n' >&2
    fi
fi
if [[ -z $vivado && -z $vivado_url && $vivado_status == 0 ]]; then
    printf 'Для установки Vivado 2017 укажи прямую ссылку на архив через --vivado-url. Текущий прогон идёт на CPU.\n'
fi

git lfs install --local
# run_tests.py подтягивает отсутствующие файлы LFS и проверяет их SHA-256 по манифесту.
args=(--download --software-only --datasets "$repo/datasets" --output "$result_dir")
if (( smoke )); then args+=(--limit 10); fi
printf 'Результаты сохраняются в %s.\n' "$result_dir"
status=0
python3.10 -u "$repo/run_tests.py" "${args[@]}" || status=$?
if (( status == 0 )); then printf 'Тесты завершены. Сводка в %s/summary.md\n' "$result_dir"; fi
if (( status == 0 && vivado_status != 0 )); then exit "$vivado_status"; fi
exit "$status"
