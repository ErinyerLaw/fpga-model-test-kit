#!/usr/bin/env bash
# Copy this file into the root of fpga-model-test-kit and run it with Bash.
set -euo pipefail

usage() {
    cat <<'EOF'
Формат запуска
  bash run_fpga_tests.sh                         Полные тесты CNV, ResNet-18 и YOLOv8n на CPU
  bash run_fpga_tests.sh --check-only            Только проверка инструментов
  bash run_fpga_tests.sh --check-vivado          Проверка Vivado 2017 и XSIM с локальной настройкой
  bash run_fpga_tests.sh --smoke                 По 10 изображений на вариант модели
  bash run_fpga_tests.sh --vivado-url URL --accept-vivado-license
      Установка Vivado 2017 из полного Linux-архива .tar.gz при его отсутствии

Для WebDAV с авторизацией задай FPGA_NEXTCLOUD_USER. Пароль запросит загрузчик.
Для установки Vivado можно указать --vivado-edition 'НАЗВАНИЕ РЕДАКЦИИ'.
Путь к установленной Vivado можно задать через FPGA_VIVADO_2017_BIN (файл bin/vivado).
Архив, Vivado и кеши хранятся в .fpga-local. Python-пакеты хранятся в .venv.
Датасеты и результаты хранятся в datasets и test-results.
EOF
}

die() {
    printf 'Ошибка. %s\n' "$*" >&2
    exit 1
}

check_only=0
check_vivado=0
smoke=0
vivado_url=''
vivado_edition='Vivado System Edition'
accept_vivado_license=0
while (( $# )); do
    case "$1" in
        --check-only) check_only=1; shift ;;
        --check-vivado) check_vivado=1; shift ;;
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
compat_dir="$local_dir/compat-vivado"
compat_lib="$compat_dir/lib/x86_64-linux-gnu"
result_dir="$repo/test-results/full"
[[ $smoke == 0 ]] || result_dir="$repo/test-results/smoke"
[[ $check_vivado == 0 ]] || result_dir="$local_dir/vivado-2017-check"

have_python() {
    command -v python3.10 >/dev/null 2>&1 &&
        python3.10 -m ensurepip --version >/dev/null 2>&1 &&
        python3.10 -m venv --help >/dev/null 2>&1
}

have_git_lfs() {
    command -v git >/dev/null 2>&1 && git lfs version >/dev/null 2>&1
}

run_vivado_tool() {
    if [[ -r $compat_lib/libtinfo.so.5 ]]; then
        LD_LIBRARY_PATH="$compat_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$@"
    else
        "$@"
    fi
}

find_vivado_2017() {
    local binary version
    vivado=''
    vivado_problem=''
    for binary in "${FPGA_VIVADO_2017_BIN:-}" \
        "$vivado_dir"/Vivado/2017.*/bin/vivado "$local_dir"/xilinx-2017/Vivado/2017.*/bin/vivado \
        "$repo"/../xilinx-2017/Vivado/2017.*/bin/vivado /opt/Xilinx/Vivado/2017.*/bin/vivado \
        /tools/Xilinx/Vivado/2017.*/bin/vivado /tools/Vivado/2017.*/bin/vivado \
        /usr/local/Xilinx/Vivado/2017.*/bin/vivado "$(command -v vivado || true)"; do
        [[ -x $binary ]] || continue
        if version=$(run_vivado_tool "$binary" -version 2>&1); then
            if [[ $version =~ Vivado[[:space:]]v2017\.[0-9]+ ]]; then
                vivado=$(realpath -- "$binary")
                return
            fi
        elif [[ -z $vivado_problem ]]; then
            vivado_problem=$(printf '%s\n%s' "$binary" "$version")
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
find_vivado_2017 || true
if [[ -n $vivado ]]; then
    printf 'Vivado 2017 найден по пути %s\n' "$vivado"
    vivado_bin=$(dirname -- "$vivado")
    for utility in xvlog xelab xsim; do
        if [[ ! -x $vivado_bin/$utility ]]; then
            printf 'По пути Vivado отсутствует %s.\n' "$utility"
        fi
    done
elif [[ -n $vivado_problem ]]; then
    printf 'Ошибка запуска Vivado\n%s\n' "$vivado_problem" >&2
    if [[ $vivado_problem == *libtinfo.so.5* ]]; then
        printf 'Для локальной установки библиотеки запусти bash run_fpga_tests.sh --check-vivado.\n'
    fi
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

install_vivado_compat() {
    local package='libtinfo5_6.3-2ubuntu0.4_amd64.deb'
    local sha256='ced0914b02b9ea9b1a221c1d273eb454dbb2630a9a2976043044a99be5495a28'
    local package_path='pool/universe/n/ncurses'

    [[ $(uname -m) == x86_64 ]] || die 'Локальный пакет libtinfo5 подготовлен для Linux x86_64.'
    command -v dpkg-deb >/dev/null || die 'Для распаковки libtinfo5 нужен dpkg-deb.'
    mkdir -p "$compat_dir"
    printf 'Загружаю libtinfo5 в %s.\n' "$compat_dir"
    download "https://security.ubuntu.com/ubuntu/$package_path/$package" "$compat_dir/$package" ||
        download "https://snapshot.ubuntu.com/ubuntu/20261216T000000Z/$package_path/$package" "$compat_dir/$package" ||
        die 'Не удалось скачать libtinfo5 из архивов Ubuntu.'
    printf '%s  %s\n' "$sha256" "$compat_dir/$package" | sha256sum -c - ||
        die "Ошибка контрольной суммы $compat_dir/$package."
    dpkg-deb -x "$compat_dir/$package" "$compat_dir"
    [[ -r $compat_lib/libtinfo.so.5 ]] || die 'В распакованном пакете отсутствует libtinfo.so.5.'
}

run_xsim_probe() (
    local work_dir vivado_bin
    vivado_bin=$(dirname -- "$vivado")
    work_dir=$(mktemp -d "$result_dir/xsim.XXXXXX") || return
    cd -- "$work_dir" || return
    printf 'Рабочий каталог XSIM %s\n' "$work_dir"
    cat > check.v <<'EOF'
`timescale 1ns/1ps
module fpga_kit_xsim_check;
    reg [7:0] value;
    initial begin
        value = 8'd2 + 8'd3;
        #1;
        if (value === 8'd5) $display("FPGA_KIT_XSIM_OK");
        $finish;
    end
endmodule
EOF
    run_vivado_tool "$vivado_bin/xvlog" check.v &&
        run_vivado_tool "$vivado_bin/xelab" work.fpga_kit_xsim_check -s fpga_kit_xsim_check &&
        run_vivado_tool "$vivado_bin/xsim" fpga_kit_xsim_check -runall -log xsim.log &&
        grep -Fq 'FPGA_KIT_XSIM_OK' xsim.log
)

if (( check_vivado )); then
    if [[ -z $vivado && $vivado_problem == *libtinfo.so.5* ]]; then
        install_vivado_compat
        find_vivado_2017 || die "$vivado_problem"
    fi
    [[ -n $vivado ]] ||
        die 'Vivado 2017 не запустилась. Проверь сообщение выше или укажи FPGA_VIVADO_2017_BIN.'
    printf 'Проверяю XSIM из %s.\n' "$vivado"
    if ! run_xsim_probe >"$result_dir/xsim.log" 2>&1; then
        cat "$result_dir/xsim.log" >&2
        if [[ ! -r $compat_lib/libtinfo.so.5 ]] && grep -Fq 'libtinfo.so.5' "$result_dir/xsim.log"; then
            install_vivado_compat
            if ! run_xsim_probe >"$result_dir/xsim.log" 2>&1; then
                cat "$result_dir/xsim.log" >&2
                die "XSIM не прошёл проверку. Журнал $result_dir/xsim.log"
            fi
        else
            die "XSIM не прошёл проверку. Журнал $result_dir/xsim.log"
        fi
    fi
    printf 'XSIM прошёл проверку. Журнал %s/xsim.log\n' "$result_dir"
    exit 0
fi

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
    if install_vivado && find_vivado_2017; then
        run_vivado_tool "$vivado" -version
    else
        vivado_status=1
        printf 'Установка Vivado 2017 не завершилась. Запускаю программные тесты на CPU.\n' >&2
    fi
fi
if [[ -z $vivado && -z $vivado_problem && -z $vivado_url && $vivado_status == 0 ]]; then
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
