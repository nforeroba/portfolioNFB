# MLflow 3.18.0 con HTTPS y autenticación

Publicar el servidor local de MLflow en `https://app-novabi.empresa.co/mlflow`, con usuario y contraseña.

## Paso 0. [3.130] Descargas: lo único que necesita internet

Haz este paso durante tu ventana de internet. **Todo lo demás se ejecuta sin conexión.** El MLflow actual sigue funcionando mientras tanto: aquí no se detiene ni se modifica.

Se descargan dos cosas, ambas en el 3.130. El 3.132 no necesita internet.

| Qué | Para qué |
|---|---|
| Ambiente virtual `mlflow-auth-env` con `mlflow[auth]==3.18.0` | Ejecutar MLflow con usuarios y contraseñas, y el script que los administra |
| `nginx` | Proxy del 3.130 |

El ambiente actual, `mlflow-env`, queda intacto para poder volver atrás.

### 0.1 Antes de conectarte

Crea el ambiente virtual nuevo y la lista de paquetes que ya usas, para instalar las mismas versiones:

```bash
cd /opt/mlflow
sudo install -d -o admin -g "$(id -gn admin)" /opt/mlflow/mlflow-auth-env
sudo -H -u admin mlflow-env/bin/python -m venv /opt/mlflow/mlflow-auth-env

sudo -H -u admin mlflow-env/bin/python -c "
import importlib.metadata as m
for x in sorted({f'{d.metadata[\"Name\"]}=={d.version}' for d in m.distributions()}):
    if '+' not in x: print(x)
" | sudo tee /opt/mlflow/requisitos.txt

ls mlflow-auth-env/bin/pip
```

- `requisitos.txt` debe incluir `mlflow==3.18.0`.
- El último comando debe mostrar `mlflow-auth-env/bin/pip`. Si la creación del ambiente falló por `ensurepip`, sigue la nota del paso 0.2.

Deja listos los comandos del paso 0.2 para pegarlos en cuanto tengas conexión.

### 0.2 Con internet

Primero las librerías, que son la descarga más pesada (unos 200 MB en total):

```bash
cd /opt/mlflow
sudo -H -u admin mlflow-auth-env/bin/pip install \
    -r requisitos.txt \
    'mlflow[auth]==3.18.0'
```

Después, nginx:

```bash
sudo apt update
sudo apt install -y nginx
sudo systemctl disable --now nginx
```

nginx queda instalado pero apagado hasta el paso 7.

**Si algo falla:**

- **`pip` no puede instalar algún paquete de `requisitos.txt`:** instala solo lo indispensable. Bastará, salvo que tu MLflow use paquetes adicionales, como `boto3` o `psycopg2`:

  ```bash
  sudo -H -u admin mlflow-auth-env/bin/pip install 'mlflow[auth]==3.18.0'
  ```

- **Se corta la conexión:** repite el mismo comando. `pip` reutiliza los paquetes que ya terminó de descargar.
- **El ambiente no se creó en el paso 0.1 (`ensurepip`):** instala el paquete que falta, repite el `python -m venv` del paso 0.1 y luego el `pip install`:

  ```bash
  V=$(/opt/mlflow/mlflow-env/bin/python -c 'import sys; print("%d.%d" % sys.version_info[:2])')
  sudo apt update && sudo apt install -y python$V-venv
  ```

### 0.3 Comprueba antes de desconectarte

```bash
cd /opt/mlflow
sudo -H -u admin mlflow-auth-env/bin/mlflow --version
sudo -H -u admin mlflow-auth-env/bin/python -c "import mlflow.server, flask_wtf; print('autenticación: OK')"
sudo -H -u admin mlflow-auth-env/bin/pip check
/usr/sbin/nginx -v
openssl version
```

- [ ] `mlflow, version 3.18.0`
- [ ] `autenticación: OK`
- [ ] `No broken requirements found.`
- [ ] nginx y openssl muestran su versión

Si todo aparece, **ya puedes desconectarte**. Si `pip check` reporta un conflicto, comprueba si `mlflow-env` tiene el mismo: en ese caso ya existía y no viene de esta instalación.

## 1. Cómo queda

```text
Navegador / Python
      |  HTTPS 443 (certificado de la empresa)
      v
nginx en xxx.xx.3.132   (app-novabi.empresa.co)
      |  HTTPS 8443 (certificado interno)
      v
nginx en xxx.16.3.130   (solo acepta al 3.132)
      |  HTTP 127.0.0.1:8019 (no sale del equipo)
      v
MLflow con basic-auth
      |-- /opt/mlflow/data/mlflow.db       experimentos, runs, trazas
      |-- /opt/mlflow/data/basic_auth.db   usuarios y permisos
      '-- /opt/mlflow/artifacts            artefactos
```

El nginx del 3.130 cumple dos funciones: cifra el tramo entre los dos servidores y evita que alguien llegue a MLflow sin pasar por el 3.132.

### Antes de empezar

- Cada paso indica el servidor: **[3.130]** o **[3.132]**.
- Reemplaza `xxx.16.3.130` y `xxx.xx.3.132` por las IP reales, y `app-novabi.empresa.co` por tu dominio si es otro.
- Se asume Ubuntu o Debian, y un usuario con `sudo` en ambos servidores.
- Desde aquí no se necesita internet. Si no has hecho el paso 0, hazlo primero.
- **Habrá una interrupción:** MLflow se detiene en el paso 3 y, desde el 6, `http://xxx.16.3.130:8019` deja de funcionar para los clientes. Avisa antes.

## 2. Credenciales: cuáles existen y dónde se crean

| Credencial | ¿La creas tú? | Paso | Para qué sirve |
|---|---|---|---|
| Usuario `admin` de **Linux** | No, ya existe | - | Ejecuta el servicio (`User=admin`) |
| Usuario `admin` de **MLflow** | Sí: tú generas la contraseña y MLflow crea el usuario | 5 y 6 | Administrar usuarios y permisos |
| Clave secreta de Flask | Sí | 5 | Protección CSRF. Nadie la escribe para entrar |
| Usuarios de MLflow (personas y aplicaciones) | Sí | 10 | Entrar a la UI y registrar runs |
| API key Bearer | Opcional | 13 | Clientes que solo aceptan un token |

El `admin` de Linux y el `admin` de MLflow son cuentas distintas, con contraseñas distintas. Guarda las contraseñas en un gestor de contraseñas.

## 3. [3.130] Respaldo

Detén el servicio y respalda los datos y la unidad de systemd:

```bash
sudo systemctl stop mlflow
sudo cp -a /opt/mlflow/data /opt/mlflow/data.bak-$(date +%F)
sudo cp -a /etc/systemd/system/mlflow.service /opt/mlflow/mlflow.service.bak
```

MLflow queda detenido hasta el paso 6.

## 4. [3.130] Configuración de la autenticación

Crea `/opt/mlflow/basic_auth.ini`:

```ini
[mlflow]
default_permission = READ
database_uri = sqlite:////opt/mlflow/data/basic_auth.db
admin_username = admin
authorization_function = mlflow.server.auth:authenticate_request_basic_auth
```

- `default_permission = READ`: todo usuario autenticado puede ver todos los experimentos. Usa `NO_PERMISSIONS` si cada usuario solo debe ver lo que le asignes.
- `database_uri`: la ruta es absoluta y lleva cuatro barras. **No crees `basic_auth.db` a mano**: MLflow lo hace en el paso 6.
- `admin_username`: nombre del administrador de MLflow.

```bash
sudo chown admin: /opt/mlflow/basic_auth.ini
sudo chmod 600 /opt/mlflow/basic_auth.ini
```

## 5. [3.130] Contraseña del administrador y clave secreta

**Aquí se define la contraseña del usuario `admin` de MLflow.** Genera los dos valores:

```bash
echo "Contraseña del admin de MLflow: $(openssl rand -hex 16)"
echo "Clave secreta de Flask:         $(openssl rand -hex 32)"
```

Guarda la contraseña del admin en tu gestor ahora: la necesitas en el paso 10 y MLflow no permite consultarla después. Si prefieres inventarla, usa al menos 12 caracteres.

Crea `/opt/mlflow/mlflow.env` con esos valores:

```ini
MLFLOW_AUTH_CONFIG_PATH=/opt/mlflow/basic_auth.ini
MLFLOW_FLASK_SERVER_SECRET_KEY=PEGA_AQUI_LA_CLAVE_SECRETA
MLFLOW_AUTH_ADMIN_PASSWORD=PEGA_AQUI_LA_CONTRASENA_DEL_ADMIN
MLFLOW_SERVER_ALLOWED_HOSTS=app-novabi.empresa.co,localhost:*,127.0.0.1:*
MLFLOW_SERVER_CORS_ALLOWED_ORIGINS=https://app-novabi.empresa.co
MLFLOW_DISABLE_TELEMETRY=true
```

`MLFLOW_DISABLE_TELEMETRY` evita que MLflow intente enviar datos de uso a internet.

```bash
sudo chown root:root /opt/mlflow/mlflow.env
sudo chmod 600 /opt/mlflow/mlflow.env
```

## 6. [3.130] Servicio de systemd y primer arranque

Reemplaza el contenido de `/etc/systemd/system/mlflow.service`:

```ini
[Unit]
Description=Servidor Local de MLflow 3.18.0 para ML y GenAI
After=network.target

[Service]
Type=simple
User=admin
WorkingDirectory=/opt/mlflow
EnvironmentFile=/opt/mlflow/mlflow.env
ExecStart=/opt/mlflow/mlflow-auth-env/bin/mlflow server \
    --app-name basic-auth \
    --static-prefix /mlflow \
    --backend-store-uri sqlite:////opt/mlflow/data/mlflow.db \
    --artifacts-destination /opt/mlflow/artifacts \
    --host 127.0.0.1 --port 8019 --workers 4
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Cambios frente a tu archivo original:

- `mlflow-auth-env` es el ambiente virtual creado en el paso 0.
- `--app-name basic-auth` activa la autenticación.
- `--static-prefix /mlflow` hace que MLflow funcione bajo `/mlflow`.
- `--host 127.0.0.1` impide el acceso directo desde la red.
- `EnvironmentFile` reemplaza la línea `Environment=`.

Arranca el servicio:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now mlflow
sudo systemctl status mlflow --no-pager
```

**En este arranque MLflow crea `basic_auth.db` y el usuario `admin`** con la contraseña del paso 5. Espera unos 30 segundos y comprueba:

```bash
ls -l /opt/mlflow/data/
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8019/mlflow/
curl -s -o /dev/null -w '%{http_code}\n' -u admin http://127.0.0.1:8019/mlflow/
```

- Deben existir `mlflow.db` y `basic_auth.db`.
- El primer `curl` debe dar `401`.
- El segundo pide la contraseña del admin de MLflow y debe dar `200`.

Solo si obtuviste `200`, borra la contraseña del archivo. Ya quedó guardada, hasheada, en `basic_auth.db`:

```bash
sudo sed -i '/^MLFLOW_AUTH_ADMIN_PASSWORD=/d' /opt/mlflow/mlflow.env
sudo chmod 600 /opt/mlflow/data/basic_auth.db
sudo systemctl restart mlflow
```

## 7. [3.130] Configurar nginx

nginx ya quedó instalado en el paso 0. Quita su sitio de ejemplo:

```bash
sudo rm -f /etc/nginx/sites-enabled/default
```

Genera el certificado interno, válido por 10 años. Solo lo usa el 3.132 para reconocer a este servidor:

```bash
sudo mkdir -p /etc/nginx/ssl
sudo openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
    -keyout /etc/nginx/ssl/mlflow-interno.key \
    -out /etc/nginx/ssl/mlflow-interno.crt \
    -subj "/CN=mlflow-interno" \
    -addext "subjectAltName=DNS:mlflow-interno"
sudo chmod 600 /etc/nginx/ssl/mlflow-interno.key
```

Crea `/etc/nginx/sites-available/mlflow`:

```nginx
server {
    listen 8443 ssl;
    server_name mlflow-interno;

    ssl_certificate     /etc/nginx/ssl/mlflow-interno.crt;
    ssl_certificate_key /etc/nginx/ssl/mlflow-interno.key;
    ssl_protocols       TLSv1.2 TLSv1.3;

    # Solo el proxy de NOVA puede entrar
    allow xxx.xx.3.132;
    deny  all;

    location /mlflow/ {
        proxy_pass http://127.0.0.1:8019;   # sin "/" al final
        proxy_http_version 1.1;

        # No quites estos encabezados (ver nota)
        proxy_set_header Host              $http_host;
        proxy_set_header X-Real-IP         $http_x_real_ip;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto https;

        client_max_body_size 0;
        proxy_request_buffering off;
        proxy_buffering off;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
}
```

> **Nota de seguridad:** MLflow incluye un asistente que ejecuta herramientas en el servidor y que solo se permite desde el propio equipo. Como este nginx está en la misma máquina, los encabezados `X-Forwarded-*` son lo que le indica a MLflow que la petición viene de fuera. Sin ellos, la trataría como local.

Activa el sitio:

```bash
sudo ln -sf /etc/nginx/sites-available/mlflow /etc/nginx/sites-enabled/mlflow
sudo nginx -t
sudo systemctl enable nginx
sudo systemctl restart nginx
```

Si usas `ufw` en este servidor (`sudo ufw status` dice `active`), abre el puerto solo para el proxy:

```bash
sudo ufw allow from xxx.xx.3.132 to any port 8443 proto tcp
```

Si había una regla que abría el 8019, elimínala: ya no se usa desde la red.

## 8. Copiar el certificado interno al 3.132

Copia solo el `.crt`. **La clave `.key` nunca sale del 3.130.**

**[3.130]** Muestra el certificado y copia todo el texto, incluidas las líneas `BEGIN` y `END`:

```bash
sudo cat /etc/nginx/ssl/mlflow-interno.crt
```

**[3.132]** Pégalo en un archivo nuevo:

```bash
sudo mkdir -p /etc/nginx/ssl
sudo nano /etc/nginx/ssl/mlflow-interno.crt
```

Comprueba la conexión entre los servidores:

```bash
curl -s -o /dev/null -w '%{http_code}\n' \
    --cacert /etc/nginx/ssl/mlflow-interno.crt \
    --resolve mlflow-interno:8443:xxx.16.3.130 \
    -H 'Host: app-novabi.empresa.co' \
    https://mlflow-interno:8443/mlflow/
```

Debe dar `401`: hay conexión y MLflow pide credenciales.

## 9. [3.132] Publicar `/mlflow` en el nginx de NOVA

Ubica el archivo que contiene el sitio:

```bash
sudo nginx -T 2>/dev/null | grep -E '# configuration file|server_name|listen'
```

Respáldalo **fuera** de `sites-enabled` y `conf.d`, para que nginx no cargue la copia:

```bash
sudo cp -a /ruta/del/archivo-del-sitio /root/nginx-novabi.bak
```

Dentro del bloque `server` que tiene `listen 443 ssl` y `server_name app-novabi.empresa.co`, agrega esto. No toques los certificados ni los demás `location`:

```nginx
    location = /mlflow {
        return 301 /mlflow/;
    }

    location ^~ /mlflow/ {
        proxy_pass https://xxx.16.3.130:8443;   # sin "/" al final
        proxy_http_version 1.1;

        # Verifica que el destino sea realmente el 3.130
        proxy_ssl_trusted_certificate /etc/nginx/ssl/mlflow-interno.crt;
        proxy_ssl_verify       on;
        proxy_ssl_name         mlflow-interno;
        proxy_ssl_server_name  on;

        proxy_set_header Host              $host;
        proxy_set_header X-Real-IP         $remote_addr;
        proxy_set_header X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        client_max_body_size 0;
        proxy_request_buffering off;
        proxy_buffering off;
        proxy_read_timeout 600s;
        proxy_send_timeout 600s;
    }
```

```bash
sudo nginx -t && sudo systemctl reload nginx
```

Abre `https://app-novabi.empresa.co/mlflow` en el navegador y entra con el usuario `admin` de MLflow. Comprueba también que el resto de NOVA siga funcionando.

## 10. [3.130] Crear usuarios y contraseñas de MLflow

La página `/mlflow/signup` no funciona con el prefijo (da 404), así que los usuarios se crean con este script.

Crea `/opt/mlflow/usuarios.py`:

```python
"""Administra usuarios de MLflow. Pide la contraseña del admin de MLflow."""
import argparse
import getpass
import os
import secrets

from mlflow.server import get_app_client

URI = "http://127.0.0.1:8019/mlflow"

p = argparse.ArgumentParser(description=__doc__)
sub = p.add_subparsers(dest="accion", required=True)
for accion in ("crear", "clave", "borrar"):
    sub.add_parser(accion).add_argument("usuario")
permiso = sub.add_parser("permiso")
permiso.add_argument("usuario")
permiso.add_argument("experimento", help="ID del experimento")
permiso.add_argument("nivel", choices=["READ", "EDIT", "MANAGE", "NO_PERMISSIONS"])
a = p.parse_args()

os.environ["MLFLOW_TRACKING_USERNAME"] = "admin"
os.environ["MLFLOW_TRACKING_PASSWORD"] = getpass.getpass("Contraseña del admin de MLflow: ")
auth = get_app_client("basic-auth", tracking_uri=URI)

if a.accion == "crear":
    clave = secrets.token_hex(24)
    auth.create_user(username=a.usuario, password=clave)
    print(f"Usuario creado: {a.usuario}\nContraseña:     {clave}")
    print("Guárdala ahora: no se puede volver a consultar.")
elif a.accion == "clave":
    clave = secrets.token_hex(24)
    auth.update_user_password(a.usuario, clave)
    print(f"Contraseña nueva de {a.usuario}: {clave}")
elif a.accion == "borrar":
    auth.delete_user(a.usuario)
    print(f"Usuario borrado: {a.usuario}")
else:
    auth.grant_user_permission(a.usuario, "experiment", a.experimento, a.nivel)
    print(f"{a.usuario} ahora tiene {a.nivel} en el experimento {a.experimento}")
```

### Crear los usuarios

Crea un usuario por persona y uno por aplicación. Así puedes revocar uno sin afectar a los demás. Por ejemplo:

```bash
cd /opt/mlflow
sudo -u admin mlflow-auth-env/bin/python usuarios.py crear nicolas        # una persona
sudo -u admin mlflow-auth-env/bin/python usuarios.py crear svc-pipeline   # una aplicación
```

El script pide primero la contraseña del `admin` de MLflow. Luego genera la del usuario nuevo y la muestra **una sola vez**. La de `svc-pipeline` funciona como su API key.

### Dar permisos sobre experimentos que ya existían

Un usuario nuevo tiene control total sobre los experimentos que él cree, pero en los anteriores solo puede leer. Para que pueda escribir, dale `EDIT`:

```bash
sudo -u admin mlflow-auth-env/bin/python usuarios.py permiso svc-pipeline 1 EDIT
```

El `1` es el ID del experimento. Lo ves en la URL de la UI: `/mlflow/#/experiments/1`.

### Otras tareas

```bash
sudo -u admin mlflow-auth-env/bin/python usuarios.py clave svc-pipeline    # contraseña nueva
sudo -u admin mlflow-auth-env/bin/python usuarios.py borrar svc-pipeline   # revocar el acceso
```

Para cambiar la contraseña del administrador, usa `clave admin`.

## 11. Configurar los clientes

En cada equipo o aplicación que use MLflow:

```bash
export MLFLOW_TRACKING_URI=https://app-novabi.empresa.co/mlflow
export MLFLOW_TRACKING_USERNAME=svc-pipeline
export MLFLOW_TRACKING_PASSWORD='la contraseña del paso 10'
```

Si el certificado de la empresa lo emitió una CA interna, agrega:

```bash
export MLFLOW_TRACKING_SERVER_CERT_PATH=/ruta/ca-empresa.crt
```

Prueba completa, con un run y un artefacto:

```python
import mlflow

mlflow.set_experiment("prueba-autenticacion")
with mlflow.start_run() as run:
    mlflow.log_metric("ok", 1)
    mlflow.log_text("hola", "hola.txt")

print(mlflow.artifacts.load_text(f"{run.info.artifact_uri}/hola.txt"))
```

Debe imprimir `hola`, y el run debe aparecer en la UI. No escribas las contraseñas en el código ni las subas a Git.

## 12. Verificación final

| Desde | Comando | Resultado esperado |
|---|---|---|
| Tu equipo | `curl -s -o /dev/null -w '%{http_code}\n' https://app-novabi.empresa.co/mlflow/` | `401` |
| Tu equipo | El mismo, con `-u svc-pipeline` | `200` |
| Tu equipo | `curl -m 5 http://xxx.16.3.130:8019/mlflow/` | Sin conexión |
| Tu equipo | `curl -k -m 5 https://xxx.16.3.130:8443/mlflow/` | `403` o sin conexión |

Comprueba también que el asistente esté bloqueado desde fuera. El comando pide la contraseña del admin:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -u admin \
    https://app-novabi.empresa.co/mlflow/ajax-api/3.0/mlflow/assistant/providers/claude_code/health
```

Debe dar `403`. Con cualquier otro código, revisa los encabezados `X-Forwarded-*` del paso 7.

## 13. Opcional: API key con Bearer

MLflow no tiene API keys nativas. Si un cliente solo acepta un token, nginx puede traducirlo al usuario y contraseña correspondientes. Si no lo necesitas, omite este paso.

**[3.132]** Genera la API key y el valor en base64:

```bash
echo "API key: $(openssl rand -hex 32)"
read -rsp 'Contraseña de svc-pipeline: ' P; echo
printf 'svc-pipeline:%s' "$P" | base64 -w0; echo; unset P
```

Crea `/etc/nginx/conf.d/mlflow-apikeys.conf`, con una línea `Bearer` por cada API key:

```nginx
map_hash_bucket_size 256;
map $http_authorization $mlflow_auth {
    default              $http_authorization;
    "Bearer TU_API_KEY"  "Basic TU_BASE64";
}
```

Protégelo, porque el base64 no cifra la contraseña:

```bash
sudo chown root:root /etc/nginx/conf.d/mlflow-apikeys.conf
sudo chmod 600 /etc/nginx/conf.d/mlflow-apikeys.conf
```

En el `location ^~ /mlflow/` del paso 9, agrega esta línea y recarga nginx:

```nginx
        proxy_set_header Authorization $mlflow_auth;
```

```bash
sudo nginx -t && sudo systemctl reload nginx
```

El cliente usa la API key, sin usuario ni contraseña:

```bash
unset MLFLOW_TRACKING_USERNAME MLFLOW_TRACKING_PASSWORD
export MLFLOW_TRACKING_URI=https://app-novabi.empresa.co/mlflow
export MLFLOW_TRACKING_TOKEN='tu API key'
```

Si cambias la contraseña de `svc-pipeline`, actualiza también el base64.

## 14. Respaldos

Respalda las dos bases y los artefactos. Este comando copia las bases sin detener el servicio:

```bash
D=/opt/mlflow/backups/$(date +%F)
sudo install -d -o admin -m 700 /opt/mlflow/backups "$D"
for db in mlflow basic_auth; do
    sudo -u admin /opt/mlflow/mlflow-auth-env/bin/python -c "import sqlite3,sys; sqlite3.connect(sys.argv[1]).backup(sqlite3.connect(sys.argv[2]))" \
        /opt/mlflow/data/$db.db "$D/$db.db"
done
```

Copia aparte `/opt/mlflow/artifacts`, y guarda los respaldos en otro equipo.

## 15. Solución de problemas

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| El servicio no arranca y menciona la contraseña del admin | `basic_auth.db` está vacía y falta la variable | Repite el paso 5 y reinicia |
| `ModuleNotFoundError` al arrancar | Falta un paquete en `mlflow-auth-env` | Repite el `pip install` del paso 0.2 (requiere internet) |
| `502 Bad Gateway` | MLflow o el nginx del 3.130 están caídos, o falla el certificado interno | Revisa los registros en ambos servidores |
| `403` con un usuario válido, al escribir | No tiene permiso en ese experimento | Dale `EDIT` (paso 10) |
| `403` en todas las peticiones | La IP del 3.132 no coincide con `allow`, o falta el dominio en `MLFLOW_SERVER_ALLOWED_HOSTS` | Revisa los pasos 5 y 7 |
| `404` en la UI | Sobra una `/` al final de `proxy_pass`, o falta `--static-prefix` | Revisa los pasos 6, 7 y 9 |
| `401` en clientes que antes funcionaban | Faltan las credenciales | Paso 11 |
| Olvidaste la contraseña del admin | No se puede recuperar | Ver abajo |

Registros:

```bash
sudo journalctl -u mlflow -n 100 --no-pager
sudo tail -n 50 /var/log/nginx/error.log
```

**Contraseña del admin perdida:** detén MLflow, mueve `basic_auth.db` a otra carpeta y repite los pasos 5 y 6. Se pierden los usuarios y permisos, que debes crear de nuevo, pero no los experimentos.

## 16. Volver atrás

**[3.132]** Restaura el sitio. Si hiciste el paso 13, borra también `mlflow-apikeys.conf`:

```bash
sudo cp -a /root/nginx-novabi.bak /ruta/del/archivo-del-sitio
sudo nginx -t && sudo systemctl reload nginx
```

**[3.130]** Restaura el servicio original, con el ambiente `mlflow-env`. **Queda otra vez sin autenticación**:

```bash
sudo rm -f /etc/nginx/sites-enabled/mlflow
sudo systemctl reload nginx
sudo cp /opt/mlflow/mlflow.service.bak /etc/systemd/system/mlflow.service
sudo systemctl daemon-reload
sudo systemctl restart mlflow
```

Los experimentos se conservan, porque `mlflow.db` es la misma base.
