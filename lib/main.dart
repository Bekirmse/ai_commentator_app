import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:http/http.dart' as http;

void main() {
  runApp(const AiCommentatorApp());
}

class AiCommentatorApp extends StatelessWidget {
  const AiCommentatorApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'AI Spiker',
      debugShowCheckedModeBanner: false,
      theme: ThemeData.dark().copyWith(
        scaffoldBackgroundColor: const Color(0xFF0A0A0A),
        colorScheme: const ColorScheme.dark(
          primary: Color(0xFF00FF88),
          surface: Color(0xFF1A1A1A),
        ),
      ),
      home: const CommentatorScreen(),
    );
  }
}

// ─── Status Model ─────────────────────────────────────────────────────────────

class CommentatorStatus {
  final String lastCommentary;
  final int totalCommentaries;
  final int elapsedMinutes;
  final bool isSpeaking;
  final int personCount;
  final List<int> score;
  final bool cameraOk;
  final bool isCommentaryActive;
  final List<int> visibleIds;
  final bool registrationMode;
  final int? registrationTargetId;
  final List<int> unnamedVisible;
  final int half;
  final bool isSuppressed;
  final int namedPlayerCount;
  final String geminiError;

  const CommentatorStatus({
    required this.lastCommentary,
    required this.totalCommentaries,
    required this.elapsedMinutes,
    required this.isSpeaking,
    required this.personCount,
    required this.score,
    required this.cameraOk,
    required this.isCommentaryActive,
    required this.visibleIds,
    required this.registrationMode,
    this.registrationTargetId,
    required this.unnamedVisible,
    this.half = 1,
    this.isSuppressed = false,
    this.namedPlayerCount = 0,
    this.geminiError = '',
  });

  factory CommentatorStatus.fromJson(Map<String, dynamic> json) {
    final rawScore = json['score'] as List<dynamic>? ?? [0, 0];
    final rawVisibleIds = json['visible_ids'] as List<dynamic>? ?? [];
    final rawUnnamed = json['unnamed_visible'] as List<dynamic>? ?? [];
    return CommentatorStatus(
      lastCommentary: json['last_commentary'] as String? ?? '',
      totalCommentaries: json['total_commentaries'] as int? ?? 0,
      elapsedMinutes: json['elapsed_minutes'] as int? ?? 0,
      isSpeaking: json['is_speaking'] as bool? ?? false,
      personCount: json['person_count'] as int? ?? 0,
      score: [rawScore[0] as int? ?? 0, rawScore[1] as int? ?? 0],
      cameraOk: json['camera_ok'] as bool? ?? true,
      isCommentaryActive: json['is_commentary_active'] as bool? ?? false,
      visibleIds: rawVisibleIds.map((e) => e as int).toList(),
      registrationMode: json['registration_mode'] as bool? ?? false,
      registrationTargetId: json['registration_target_id'] as int?,
      unnamedVisible: rawUnnamed.map((e) => e as int).toList(),
      half: json['half'] as int? ?? 1,
      isSuppressed: json['is_suppressed'] as bool? ?? false,
      namedPlayerCount: json['named_player_count'] as int? ?? 0,
      geminiError: json['gemini_error'] as String? ?? '',
    );
  }

  static CommentatorStatus empty() => const CommentatorStatus(
    lastCommentary: '',
    totalCommentaries: 0,
    elapsedMinutes: 0,
    isSpeaking: false,
    personCount: 0,
    score: [0, 0],
    cameraOk: true,
    isCommentaryActive: false,
    visibleIds: [],
    registrationMode: false,
    registrationTargetId: null,
    unnamedVisible: [],
    half: 1,
  );
}

// ─── MJPEG Stream Widget ───────────────────────────────────────────────────────

// ─── Kayıt Modu Hızlı İsim Girişi ────────────────────────────────────────────

class _QuickNameField extends StatefulWidget {
  final int targetId;
  final Future<void> Function(String name) onSave;
  const _QuickNameField({required this.targetId, required this.onSave});
  @override
  State<_QuickNameField> createState() => _QuickNameFieldState();
}

class _QuickNameFieldState extends State<_QuickNameField> {
  final _ctrl = TextEditingController();
  final _focus = FocusNode();
  bool _saving = false;

  @override
  void initState() {
    super.initState();
    // Otomatik odaklan — kullanıcı hemen yazmaya başlasın
    WidgetsBinding.instance.addPostFrameCallback((_) => _focus.requestFocus());
  }

  @override
  void didUpdateWidget(_QuickNameField old) {
    super.didUpdateWidget(old);
    // Hedef ID değişince alanı temizle ve tekrar odaklan
    if (old.targetId != widget.targetId) {
      _ctrl.clear();
      _focus.requestFocus();
    }
  }

  @override
  void dispose() {
    _ctrl.dispose();
    _focus.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    final name = _ctrl.text.trim();
    if (name.isEmpty || _saving) return;
    setState(() => _saving = true);
    await widget.onSave(name);
    _ctrl.clear();
    if (mounted) {
      setState(() => _saving = false);
      _focus.requestFocus();
    }
  }

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        Expanded(
          child: TextField(
            controller: _ctrl,
            focusNode: _focus,
            autofocus: true,
            style: const TextStyle(color: Colors.white, fontSize: 15),
            decoration: InputDecoration(
              hintText: '#${widget.targetId} için isim girin...',
              hintStyle: const TextStyle(color: Colors.grey, fontSize: 13),
              isDense: true,
              contentPadding: const EdgeInsets.symmetric(
                horizontal: 10,
                vertical: 10,
              ),
              enabledBorder: const OutlineInputBorder(
                borderSide: BorderSide(color: Color(0xFF00FF88)),
              ),
              focusedBorder: const OutlineInputBorder(
                borderSide: BorderSide(color: Color(0xFF00FF88), width: 2),
              ),
            ),
            onSubmitted: (_) => _save(),
          ),
        ),
        const SizedBox(width: 8),
        _saving
            ? const SizedBox(
                width: 20,
                height: 20,
                child: CircularProgressIndicator(
                  strokeWidth: 2,
                  color: Color(0xFF00FF88),
                ),
              )
            : IconButton(
                icon: const Icon(
                  Icons.check_circle,
                  color: Color(0xFF00FF88),
                  size: 24,
                ),
                onPressed: _save,
              ),
      ],
    );
  }
}

// ─── Roster Yeni Satır Widget'ı ──────────────────────────────────────────────

class _AddRosterRow extends StatefulWidget {
  final Future<void> Function(String id, String name) onAdd;
  const _AddRosterRow({required this.onAdd});
  @override
  State<_AddRosterRow> createState() => _AddRosterRowState();
}

class _AddRosterRowState extends State<_AddRosterRow> {
  final _idCtrl = TextEditingController();
  final _nameCtrl = TextEditingController();

  @override
  Widget build(BuildContext context) {
    return Row(
      children: [
        SizedBox(
          width: 52,
          child: TextField(
            controller: _idCtrl,
            keyboardType: TextInputType.number,
            style: const TextStyle(color: Colors.white, fontSize: 13),
            decoration: const InputDecoration(
              hintText: 'ID',
              hintStyle: TextStyle(color: Colors.grey, fontSize: 12),
              isDense: true,
              contentPadding: EdgeInsets.symmetric(horizontal: 8, vertical: 8),
              enabledBorder: OutlineInputBorder(
                borderSide: BorderSide(color: Color(0xFF444444)),
              ),
              focusedBorder: OutlineInputBorder(
                borderSide: BorderSide(color: Color(0xFF00FF88)),
              ),
            ),
          ),
        ),
        const SizedBox(width: 8),
        Expanded(
          child: TextField(
            controller: _nameCtrl,
            style: const TextStyle(color: Colors.white, fontSize: 13),
            decoration: const InputDecoration(
              hintText: 'Oyuncu adı',
              hintStyle: TextStyle(color: Colors.grey, fontSize: 12),
              isDense: true,
              contentPadding: EdgeInsets.symmetric(horizontal: 8, vertical: 8),
              enabledBorder: OutlineInputBorder(
                borderSide: BorderSide(color: Color(0xFF444444)),
              ),
              focusedBorder: OutlineInputBorder(
                borderSide: BorderSide(color: Color(0xFF00FF88)),
              ),
            ),
          ),
        ),
        const SizedBox(width: 4),
        IconButton(
          icon: const Icon(
            Icons.add_circle_outline,
            color: Color(0xFF00FF88),
            size: 20,
          ),
          onPressed: () async {
            final id = _idCtrl.text.trim();
            final name = _nameCtrl.text.trim();
            if (id.isNotEmpty && name.isNotEmpty) {
              await widget.onAdd(id, name);
              _idCtrl.clear();
              _nameCtrl.clear();
            }
          },
        ),
      ],
    );
  }
}
// ─── Oyuncu Kayıt Sihirbazı ──────────────────────────────────────────────────

// ─── Oyuncu Kayıt Sihirbazı ──────────────────────────────────────────────────

class RegistrationWizardDialog extends StatefulWidget {
  final CommentatorStatus Function() getStatus; // Anlık veri okuyucu
  final Function(String id, String name) onSaveRoster;
  final Function(bool) onToggleSpiker;
  final Map<String, String> Function() getCurrentRoster;

  const RegistrationWizardDialog({
    super.key,
    required this.getStatus,
    required this.onSaveRoster,
    required this.onToggleSpiker,
    required this.getCurrentRoster, // YENİ PARAMETRE
  });

  @override
  State<RegistrationWizardDialog> createState() =>
      _RegistrationWizardDialogState();
}

class _RegistrationWizardDialogState extends State<RegistrationWizardDialog> {
  int _step = 0;
  int _totalPlayers = 0;
  int _currentPlayerIndex = 1;
  int? _lockedId;
  Timer? _refreshTimer;

  final _countCtrl = TextEditingController();
  final _nameCtrl = TextEditingController();

  @override
  void initState() {
    super.initState();
    // Her 500ms'de bir ana ekrandaki güncel durumu kontrol et
    _refreshTimer = Timer.periodic(const Duration(milliseconds: 500), (_) {
      if (!mounted) return;

      setState(() {
        if (_step == 1 && _lockedId == null) {
          final allVisibleIds = widget.getStatus().visibleIds;
          final currentRoster = widget.getCurrentRoster();

          // Kayıtlı olmayan ID'leri filtrele
          final unregisteredIds = allVisibleIds.where((id) {
            return !currentRoster.containsKey(id.toString());
          }).toList();

          if (unregisteredIds.length == 1) {
            _lockedId = unregisteredIds.first;
          }
        }
      });
    });
  }

  @override
  void dispose() {
    _refreshTimer?.cancel();
    _countCtrl.dispose();
    _nameCtrl.dispose();
    super.dispose();
  }

  void _nextPlayer() async {
    final name = _nameCtrl.text.trim();
    if (name.isNotEmpty && _lockedId != null) {
      await widget.onSaveRoster(_lockedId.toString(), name);
      _nameCtrl.clear();

      if (_currentPlayerIndex < _totalPlayers) {
        setState(() {
          _currentPlayerIndex++;
          _lockedId = null; // Sonraki oyuncu için kilidi aç
        });
      } else {
        setState(() => _step = 2); // Bitti
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      backgroundColor: const Color(0xFF1A1A1A),
      title: const Text(
        'Oyuncu Kayıt Sihirbazı',
        style: TextStyle(color: Color(0xFF00FF88)),
      ),
      content: SizedBox(width: 400, height: 150, child: _buildBody()),
      actions: [
        if (_step == 2)
          TextButton(
            onPressed: () {
              widget.onToggleSpiker(true);
              Navigator.pop(context);
            },
            child: const Text(
              'Sistemi Başlat (Spiker Devrede)',
              style: TextStyle(
                color: Color(0xFF00FF88),
                fontWeight: FontWeight.bold,
              ),
            ),
          ),
        TextButton(
          onPressed: () => Navigator.pop(context),
          child: const Text(
            'İptal/Kapat',
            style: TextStyle(color: Colors.grey),
          ),
        ),
      ],
    );
  }

  Widget _buildBody() {
    if (_step == 0) {
      return Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          const Text(
            'Maçta toplam kaç oyuncu olacak?',
            style: TextStyle(color: Colors.white),
          ),
          const SizedBox(height: 16),
          TextField(
            controller: _countCtrl,
            keyboardType: TextInputType.number,
            style: const TextStyle(color: Colors.white),
            decoration: const InputDecoration(
              hintText: 'Örn: 10',
              focusedBorder: OutlineInputBorder(
                borderSide: BorderSide(color: Color(0xFF00FF88)),
              ),
              enabledBorder: OutlineInputBorder(
                borderSide: BorderSide(color: Colors.grey),
              ),
            ),
          ),
          const SizedBox(height: 16),
          ElevatedButton(
            style: ElevatedButton.styleFrom(
              backgroundColor: const Color(0xFF00FF88),
              foregroundColor: Colors.black,
            ),
            onPressed: () {
              final val = int.tryParse(_countCtrl.text);
              if (val != null && val > 0) {
                setState(() {
                  _totalPlayers = val;
                  _step = 1;
                });
              }
            },
            child: const Text('İleri'),
          ),
        ],
      );
    } else if (_step == 1) {
      final currentIds = widget.getStatus().visibleIds; // Anlık listeyi al

      return Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          Text(
            'Oyuncu $_currentPlayerIndex / $_totalPlayers',
            style: const TextStyle(
              color: Color(0xFF00FF88),
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 12),
          if (_lockedId == null) ...[
            const Text(
              'Sıradaki oyuncu kameraya baksın...',
              style: TextStyle(color: Colors.white),
            ),
            const SizedBox(height: 8),
            if (currentIds.isEmpty)
              const Text(
                'Kimse görünmüyor',
                style: TextStyle(color: Colors.grey, fontSize: 12),
              )
            else if (currentIds.length > 1)
              const Text(
                'Kamerada birden fazla kişi var, diğerleri çıksın!',
                style: TextStyle(color: Colors.redAccent, fontSize: 12),
              ),
          ] else ...[
            Text(
              'Sistem oyuncuyu algıladı! (ID: $_lockedId)',
              style: const TextStyle(color: Colors.amber),
            ),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _nameCtrl,
                    style: const TextStyle(color: Colors.white),
                    decoration: const InputDecoration(
                      hintText: 'Oyuncunun İsmi',
                      focusedBorder: OutlineInputBorder(
                        borderSide: BorderSide(color: Color(0xFF00FF88)),
                      ),
                      enabledBorder: OutlineInputBorder(
                        borderSide: BorderSide(color: Colors.grey),
                      ),
                    ),
                    onSubmitted: (_) => _nextPlayer(),
                  ),
                ),
                const SizedBox(width: 8),
                IconButton(
                  icon: const Icon(
                    Icons.check_circle,
                    color: Color(0xFF00FF88),
                    size: 36,
                  ),
                  onPressed: _nextPlayer,
                ),
              ],
            ),
          ],
        ],
      );
    } else {
      return const Center(
        child: Text(
          'Tüm oyuncular başarıyla kaydedildi!\nArtık maçı başlatabilirsiniz.',
          textAlign: TextAlign.center,
          style: TextStyle(color: Colors.white),
        ),
      );
    }
  }
}

// ─── MJPEG Stream Widget ───────────────────────────────────────────────────────

class MjpegStream extends StatefulWidget {
  final String url;

  const MjpegStream({super.key, required this.url});

  @override
  State<MjpegStream> createState() => _MjpegStreamState();
}

class _MjpegStreamState extends State<MjpegStream> {
  Uint8List? _frame;
  StreamSubscription? _sub;
  bool _error = false;

  @override
  void initState() {
    super.initState();
    _connect();
  }

  Future<void> _connect() async {
    setState(() => _error = false);
    try {
      final client = http.Client();
      final request = http.Request('GET', Uri.parse(widget.url));
      final response = await client.send(request);

      final List<int> buffer = [];
      final startMarker = [0xFF, 0xD8];
      final endMarker = [0xFF, 0xD9];

      _sub = response.stream.listen(
        (chunk) {
          buffer.addAll(chunk);
          while (true) {
            final start = _indexOf(buffer, startMarker);
            if (start == -1) break;
            final end = _indexOf(buffer, endMarker, start + 2);
            if (end == -1) break;

            final jpeg = Uint8List.fromList(buffer.sublist(start, end + 2));
            buffer.removeRange(0, end + 2);

            if (mounted) setState(() => _frame = jpeg);
          }
        },
        onError: (_) {
          if (mounted) setState(() => _error = true);
          Future.delayed(const Duration(seconds: 2), _connect);
        },
        onDone: () {
          if (mounted) setState(() => _error = true);
          Future.delayed(const Duration(seconds: 2), _connect);
        },
      );
    } catch (_) {
      if (mounted) setState(() => _error = true);
      Future.delayed(const Duration(seconds: 2), _connect);
    }
  }

  int _indexOf(List<int> data, List<int> pattern, [int start = 0]) {
    for (int i = start; i <= data.length - pattern.length; i++) {
      bool found = true;
      for (int j = 0; j < pattern.length; j++) {
        if (data[i + j] != pattern[j]) {
          found = false;
          break;
        }
      }
      if (found) return i;
    }
    return -1;
  }

  @override
  void dispose() {
    _sub?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_error) {
      return Container(
        color: const Color(0xFF1A1A1A),
        child: const Center(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(Icons.videocam_off, color: Color(0xFF00FF88), size: 48),
              SizedBox(height: 12),
              Text(
                'Backend\'e bağlanılamıyor\nYeniden deneniyor...',
                textAlign: TextAlign.center,
                style: TextStyle(color: Colors.grey),
              ),
            ],
          ),
        ),
      );
    }
    if (_frame == null) {
      return Container(
        color: const Color(0xFF1A1A1A),
        child: const Center(
          child: CircularProgressIndicator(color: Color(0xFF00FF88)),
        ),
      );
    }
    return Image.memory(_frame!, gaplessPlayback: true, fit: BoxFit.contain);
  }
}

// ─── Main Screen ──────────────────────────────────────────────────────────────

class CommentatorScreen extends StatefulWidget {
  const CommentatorScreen({super.key});

  @override
  State<CommentatorScreen> createState() => _CommentatorScreenState();
}

class _CommentatorScreenState extends State<CommentatorScreen> {
  static const _baseUrl = 'http://localhost:5001';
  static final _backendDir = Directory(
    '${Platform.environment['HOME']}/.ai_commentator_backend',
  );
  static String get _scriptPath => '${_backendDir.path}/commentator.py';
  static final _configFile = File(
    '${Platform.environment['HOME']}/.ai_commentator_keys.json',
  );

  CommentatorStatus _status = CommentatorStatus.empty();
  List<String> _history = [];
  Timer? _pollTimer;
  bool _connected = false;

  Process? _process;
  bool _processRunning = false;
  bool _starting = false;
  final List<String> _logs = [];

  String _geminiKey = '';
  String _elevenKey = '';
  String _cameraSource = '0'; // 0=MacBook, 1=harici, rtsp://...
  Map<String, String> _roster = {}; // track_id→isim
  bool _extracting = false;

  @override
  void initState() {
    super.initState();
    _loadKeys();
    _extractBackend();
    _startPolling();
  }

  Future<void> _extractBackend() async {
    setState(() => _extracting = true);
    await _backendDir.create(recursive: true);

    const ptFiles = {
      'yolo11n.pt',
      'yolo11s.pt',
    }; // büyük dosyalar — varsa tekrar çıkarma
    const files = [
      'commentator.py',
      'requirements.txt',
      'yolo11n.pt',
      'yolo11s.pt',
    ];
    for (final name in files) {
      final dest = File('${_backendDir.path}/$name');
      if (ptFiles.contains(name) && await dest.exists()) continue;
      final data = await rootBundle.load('assets/backend/$name');
      await dest.writeAsBytes(data.buffer.asUint8List());
    }

    setState(() => _extracting = false);
  }

  Future<void> _loadKeys() async {
    try {
      if (await _configFile.exists()) {
        final data =
            jsonDecode(await _configFile.readAsString())
                as Map<String, dynamic>;
        setState(() {
          _geminiKey = data['GEMINI_API_KEY'] as String? ?? '';
          _elevenKey = data['ELEVEN_API_KEY'] as String? ?? '';
          _cameraSource = data['CAMERA_SOURCE'] as String? ?? '0';
        });
      }
    } catch (_) {}
  }

  Future<void> _saveKeys(String gemini, String eleven, String camera) async {
    await _configFile.writeAsString(
      jsonEncode({
        'GEMINI_API_KEY': gemini,
        'ELEVEN_API_KEY': eleven,
        'CAMERA_SOURCE': camera,
      }),
    );
    setState(() {
      _geminiKey = gemini;
      _elevenKey = eleven;
      _cameraSource = camera;
    });
  }

  Future<void> _adjustScore(int team, int delta) async {
    try {
      await http
          .post(
            Uri.parse('$_baseUrl/api/score'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'team': team, 'delta': delta}),
          )
          .timeout(const Duration(seconds: 3));
    } catch (_) {}
  }

  Future<void> _saveRosterEntry(String trackId, String name) async {
    try {
      await http
          .post(
            Uri.parse('$_baseUrl/api/roster'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'id': int.tryParse(trackId) ?? -1, 'name': name}),
          )
          .timeout(const Duration(seconds: 3));
    } catch (_) {}
  }

  Future<void> _loadRoster() async {
    try {
      final res = await http
          .get(Uri.parse('$_baseUrl/api/roster'))
          .timeout(const Duration(seconds: 3));
      if (res.statusCode == 200) {
        final data = jsonDecode(res.body) as Map<String, dynamic>;
        final raw = data['roster'] as Map<String, dynamic>? ?? {};
        if (mounted) {
          setState(() => _roster = raw.map((k, v) => MapEntry(k, v as String)));
        }
      }
    } catch (_) {}
  }

  void _openSettings() {
    final geminiCtrl = TextEditingController(text: _geminiKey);
    final elevenCtrl = TextEditingController(text: _elevenKey);
    final cameraCtrl = TextEditingController(text: _cameraSource);

    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: const Color(0xFF1A1A1A),
        title: const Text(
          'Ayarlar',
          style: TextStyle(color: Color(0xFF00FF88)),
        ),
        content: SizedBox(
          width: 460,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              _keyField(geminiCtrl, 'Gemini API Key', 'GEMINI_API_KEY'),
              const SizedBox(height: 12),
              _keyField(elevenCtrl, 'ElevenLabs API Key', 'ELEVEN_API_KEY'),
              const SizedBox(height: 12),
              _plainField(
                cameraCtrl,
                'Kamera Kaynağı',
                '0 = MacBook  |  1 = Harici  |  rtsp://...',
              ),
              const SizedBox(height: 8),
              Text(
                'Kamera değişikliği backend yeniden başlatılınca etkinleşir.',
                style: const TextStyle(color: Colors.grey, fontSize: 10),
              ),
              const SizedBox(height: 4),
              Text(
                'Kayıt: ${_configFile.path}',
                style: const TextStyle(color: Colors.grey, fontSize: 10),
              ),
            ],
          ),
        ),
        actions: [
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('İptal', style: TextStyle(color: Colors.grey)),
          ),
          TextButton(
            onPressed: () async {
              await _saveKeys(
                geminiCtrl.text.trim(),
                elevenCtrl.text.trim(),
                cameraCtrl.text.trim(),
              );
              if (ctx.mounted) Navigator.pop(ctx);
            },
            child: const Text(
              'Kaydet',
              style: TextStyle(color: Color(0xFF00FF88)),
            ),
          ),
        ],
      ),
    );
  }

  Widget _plainField(TextEditingController ctrl, String label, String hint) {
    return TextField(
      controller: ctrl,
      style: const TextStyle(color: Colors.white, fontSize: 13),
      decoration: InputDecoration(
        labelText: label,
        labelStyle: const TextStyle(color: Colors.grey),
        hintText: hint,
        hintStyle: const TextStyle(color: Colors.grey, fontSize: 11),
        enabledBorder: const OutlineInputBorder(
          borderSide: BorderSide(color: Color(0xFF333333)),
        ),
        focusedBorder: const OutlineInputBorder(
          borderSide: BorderSide(color: Color(0xFF00FF88)),
        ),
      ),
    );
  }

  Future<void> _toggleRegistrationMode(bool active) async {
    try {
      await http
          .post(
            Uri.parse('$_baseUrl/api/registration'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'active': active}),
          )
          .timeout(const Duration(seconds: 3));
    } catch (_) {}
  }

  void _openRoster() {
    _loadRoster();
    showDialog(
      context: context,
      barrierDismissible: false,
      builder: (ctx) => StatefulBuilder(
        builder: (ctx, setStateDialog) {
          // Polling ile dialog güncellenir
          final targetId = _status.registrationTargetId;
          final isRegMode = _status.registrationMode;
          final unnamedCount = _status.unnamedVisible.length;

          return AlertDialog(
            backgroundColor: const Color(0xFF1A1A1A),
            title: Row(
              children: [
                const Icon(
                  Icons.badge_outlined,
                  color: Color(0xFF00FF88),
                  size: 18,
                ),
                const SizedBox(width: 8),
                const Text(
                  'Oyuncu Kaydı',
                  style: TextStyle(color: Color(0xFF00FF88)),
                ),
                const Spacer(),
                // Kayıt modu toggle
                Switch(
                  value: isRegMode,
                  activeThumbColor: const Color(0xFF00FF88),
                  onChanged: (v) async {
                    await _toggleRegistrationMode(v);
                    setStateDialog(() {});
                  },
                ),
                Text(
                  isRegMode ? 'Kayıt Açık' : 'Kayıt Kapalı',
                  style: TextStyle(
                    color: isRegMode ? const Color(0xFF00FF88) : Colors.grey,
                    fontSize: 11,
                  ),
                ),
              ],
            ),
            content: SizedBox(
              width: 420,
              child: Column(
                mainAxisSize: MainAxisSize.min,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  // Kayıt modu talimat
                  if (isRegMode) ...[
                    Container(
                      padding: const EdgeInsets.all(10),
                      decoration: BoxDecoration(
                        color: const Color(0xFF00FF88).withValues(alpha: 0.08),
                        borderRadius: BorderRadius.circular(6),
                        border: Border.all(
                          color: const Color(0xFF00FF88).withValues(alpha: 0.3),
                        ),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          if (targetId != null) ...[
                            Text(
                              '📹 Kamerada sarı çerçeveli oyuncu: #$targetId',
                              style: const TextStyle(
                                color: Color(0xFF00FF88),
                                fontSize: 12,
                              ),
                            ),
                            const SizedBox(height: 4),
                            const Text(
                              'Aşağıya ismini yaz ve Enter\'a bas.',
                              style: TextStyle(
                                color: Colors.white70,
                                fontSize: 11,
                              ),
                            ),
                          ] else if (unnamedCount == 0 &&
                              _status.personCount > 0) ...[
                            const Text(
                              '✅ Görünen tüm oyuncular kayıtlı.\nBir sonrakini kameraya getirin.',
                              style: TextStyle(
                                color: Colors.white70,
                                fontSize: 11,
                              ),
                            ),
                          ] else ...[
                            const Text(
                              'Oyuncuyu kameranın önüne geçirin.',
                              style: TextStyle(
                                color: Colors.white70,
                                fontSize: 11,
                              ),
                            ),
                          ],
                        ],
                      ),
                    ),
                    const SizedBox(height: 12),
                    // Aktif hedef için hızlı isim girişi
                    if (targetId != null)
                      _QuickNameField(
                        targetId: targetId,
                        onSave: (name) async {
                          await _saveRosterEntry(targetId.toString(), name);
                          await _loadRoster();
                          setStateDialog(() {});
                        },
                      ),
                    const SizedBox(height: 16),
                    const Divider(color: Color(0xFF333333)),
                    const SizedBox(height: 8),
                  ] else ...[
                    const Text(
                      'Kayıt modunu açın, her oyuncu kameraya geçsin.\n'
                      'Sistem otomatik hedefler, siz isim girersiniz.',
                      style: TextStyle(color: Colors.grey, fontSize: 11),
                    ),
                    const SizedBox(height: 12),
                  ],
                  // Kayıtlı oyuncular listesi
                  if (_roster.isNotEmpty) ...[
                    const Text(
                      'Kayıtlı oyuncular:',
                      style: TextStyle(color: Colors.grey, fontSize: 11),
                    ),
                    const SizedBox(height: 8),
                    ..._roster.entries.map(
                      (e) => Padding(
                        padding: const EdgeInsets.only(bottom: 6),
                        child: Row(
                          children: [
                            Container(
                              width: 32,
                              alignment: Alignment.center,
                              child: Text(
                                '#${e.key}',
                                style: const TextStyle(
                                  color: Color(0xFF00FF88),
                                  fontSize: 12,
                                  fontWeight: FontWeight.bold,
                                ),
                              ),
                            ),
                            const SizedBox(width: 8),
                            Expanded(
                              child: Text(
                                e.value,
                                style: const TextStyle(
                                  color: Colors.white,
                                  fontSize: 13,
                                ),
                              ),
                            ),
                            IconButton(
                              icon: const Icon(
                                Icons.delete_outline,
                                color: Colors.redAccent,
                                size: 16,
                              ),
                              padding: EdgeInsets.zero,
                              constraints: const BoxConstraints(),
                              onPressed: () async {
                                await _saveRosterEntry(e.key, '');
                                await _loadRoster();
                                setStateDialog(() {});
                              },
                            ),
                          ],
                        ),
                      ),
                    ),
                  ],
                ],
              ),
            ),
            actions: [
              TextButton(
                onPressed: () {
                  _toggleRegistrationMode(false);
                  Navigator.pop(ctx);
                },
                child: const Text(
                  'Kapat',
                  style: TextStyle(color: Color(0xFF00FF88)),
                ),
              ),
            ],
          );
        },
      ),
    );
  }

  Widget _keyField(TextEditingController ctrl, String label, String hint) {
    return TextField(
      controller: ctrl,
      obscureText: true,
      style: const TextStyle(color: Colors.white, fontSize: 13),
      decoration: InputDecoration(
        labelText: label,
        labelStyle: const TextStyle(color: Colors.grey),
        hintText: hint,
        hintStyle: const TextStyle(color: Colors.grey, fontSize: 12),
        enabledBorder: const OutlineInputBorder(
          borderSide: BorderSide(color: Color(0xFF333333)),
        ),
        focusedBorder: const OutlineInputBorder(
          borderSide: BorderSide(color: Color(0xFF00FF88)),
        ),
      ),
    );
  }

  void _startPolling() {
    _pollTimer = Timer.periodic(const Duration(seconds: 2), (_) => _poll());
    _poll();
  }

  Future<void> _poll() async {
    try {
      final res = await http
          .get(Uri.parse('$_baseUrl/api/status'))
          .timeout(const Duration(seconds: 3));
      if (res.statusCode == 200) {
        final status = CommentatorStatus.fromJson(
          jsonDecode(res.body) as Map<String, dynamic>,
        );
        if (mounted) {
          setState(() {
            _status = status;
            _connected = true;
          });
        }
      }
    } catch (_) {
      if (mounted) setState(() => _connected = false);
    }

    try {
      final res = await http
          .get(Uri.parse('$_baseUrl/api/history'))
          .timeout(const Duration(seconds: 3));
      if (res.statusCode == 200) {
        final data = jsonDecode(res.body) as Map<String, dynamic>;
        final list = (data['history'] as List).cast<String>();
        if (mounted) setState(() => _history = list.reversed.toList());
      }
    } catch (_) {}
  }

  Future<void> _startBackend() async {
    if (_processRunning || _starting) return;

    if (_geminiKey.isEmpty || _elevenKey.isEmpty) {
      _openSettings();
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Önce API key\'leri girin ve kaydedin.'),
          backgroundColor: Colors.redAccent,
        ),
      );
      return;
    }

    if (_extracting) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Dosyalar hazırlanıyor, bekleyin...')),
      );
      return;
    }

    setState(() {
      _starting = true;
      _logs.clear();
    });

    // YENİ EKLENEN KISIM: Zombi İşlemleri Temizle ve Kamera Kilidini Aç
    try {
      if (Platform.isMacOS || Platform.isLinux) {
        // 1. Eski takılı kalan Python işlemini öldür
        await Process.run('sh', ['-c', 'lsof -ti:5001 | xargs kill -9']);

        // 2. BİR SANİYE BEKLE: İşletim sisteminin kamerayı donanımsal olarak serbest bırakması için şart!
        await Future.delayed(const Duration(seconds: 1));
      }
    } catch (_) {}
    // ---------------------------------------------------------

    void addLog(String line) {
      if (mounted) {
        setState(() {
          _logs.add(line);
          if (_logs.length > 200) _logs.removeAt(0);
        });
      }
    }

    final reqPath = _scriptPath.replaceAll(
      'commentator.py',
      'requirements.txt',
    );

    try {
      // Önce bağımlılıkları kur
      addLog('📦 Bağımlılıklar kuruluyor...');
      final pip = await Process.start(
        'pip3',
        ['install', '-r', reqPath, '-q'],
        environment: {...Platform.environment},
      );
      pip.stdout.transform(const SystemEncoding().decoder).listen(addLog);
      pip.stderr.transform(const SystemEncoding().decoder).listen(addLog);
      final pipExit = await pip.exitCode;
      if (pipExit != 0) {
        addLog('❌ pip kurulum başarısız (exit: $pipExit)');
        if (mounted) setState(() => _starting = false);
        return;
      }
      addLog('✅ Bağımlılıklar hazır, başlatılıyor...');

      // Şimdi scripti başlat
      final process = await Process.start(
        'python3',
        [_scriptPath],
        workingDirectory: _backendDir.path,
        environment: {
          ...Platform.environment,
          'GEMINI_API_KEY': _geminiKey,
          'ELEVEN_API_KEY': _elevenKey,
          'CAMERA_SOURCE': _cameraSource,
        },
      );

      _process = process;
      if (mounted) {
        setState(() {
          _processRunning = true;
          _starting = false;
        });
      }

      process.stdout.transform(const SystemEncoding().decoder).listen(addLog);
      process.stderr.transform(const SystemEncoding().decoder).listen(addLog);

      process.exitCode.then((exitCode) async {
        if (!mounted) return;
        setState(() {
          _processRunning = false;
          _process = null;
        });
        // Auto-restart: beklenmedik çıkışta (exitCode != 0) 3 sn bekleyip yeniden başlat
        if (exitCode != 0 && _geminiKey.isNotEmpty && _elevenKey.isNotEmpty) {
          addLog(
            '⚠️ Backend çöktü (exit: $exitCode), 3 sn sonra yeniden başlatılıyor...',
          );
          await Future.delayed(const Duration(seconds: 3));
          if (mounted && !_processRunning) _startBackend();
        }
      });
    } catch (e) {
      if (mounted) {
        setState(() {
          _starting = false;
          _logs.add('Hata: $e');
        });
      }
    }
  }

  Future<void> _switchHalf(int half) async {
    try {
      await http
          .post(
            Uri.parse('$_baseUrl/api/half'),
            headers: {'Content-Type': 'application/json'},
            body: jsonEncode({'half': half}),
          )
          .timeout(const Duration(seconds: 3));
    } catch (_) {}
  }

  Future<void> _stopBackend() async {
    _process?.kill(ProcessSignal.sigint);
    await Future.delayed(const Duration(milliseconds: 500));
    _process?.kill(ProcessSignal.sigterm);
    _process = null;
    if (mounted) setState(() => _processRunning = false);
  }

  Future<void> _toggleSpiker(bool active) async {
    try {
      await http.post(
        Uri.parse('$_baseUrl/api/toggle_spiker'),
        headers: {'Content-Type': 'application/json'},
        body: jsonEncode({'active': active}),
      );
      // Status poll ile güncellenecek ama UI'ı anında yenilemek için manuel tetikliyoruz
      setState(() {
        _status = CommentatorStatus(
          lastCommentary: _status.lastCommentary,
          totalCommentaries: _status.totalCommentaries,
          elapsedMinutes: _status.elapsedMinutes,
          isSpeaking: _status.isSpeaking,
          personCount: _status.personCount,
          score: _status.score,
          cameraOk: _status.cameraOk,
          isCommentaryActive: active,
          visibleIds: _status.visibleIds,
          registrationMode: _status.registrationMode,
          registrationTargetId: _status.registrationTargetId,
          unnamedVisible: _status.unnamedVisible,
          half: _status.half,
          isSuppressed: _status.isSuppressed,
          namedPlayerCount: _status.namedPlayerCount,
          geminiError: _status.geminiError,
        );
      });
    } catch (_) {}
  }

  @override
  void dispose() {
    _pollTimer?.cancel();
    _process?.kill();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: Column(
        children: [
          _buildTopBar(),
          Expanded(
            child: Row(
              children: [
                Expanded(flex: 3, child: _buildVideoPanel()),
                SizedBox(width: 320, child: _buildSidePanel()),
              ],
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTopBar() {
    return Container(
      height: 56,
      color: const Color(0xFF111111),
      padding: const EdgeInsets.symmetric(horizontal: 20),
      child: Row(
        children: [
          const Icon(Icons.mic, color: Color(0xFF00FF88), size: 20),
          const SizedBox(width: 10),
          const Text(
            'AI SPİKER',
            style: TextStyle(
              color: Color(0xFF00FF88),
              fontWeight: FontWeight.bold,
              letterSpacing: 3,
            ),
          ),
          const SizedBox(width: 24),

          // --- BUTONLAR BURADA BAŞLIYOR ---
          if (_starting)
            const SizedBox(
              width: 16,
              height: 16,
              child: CircularProgressIndicator(
                strokeWidth: 2,
                color: Color(0xFF00FF88),
              ),
            )
          else if (!_processRunning)
            _topBarButton(
              icon: Icons.power_settings_new,
              label: 'Sistemi Aç',
              color: Colors.white,
              onPressed: _startBackend,
            )
          else ...[
            // Sistem çalışıyor ama spiker kapalıysa (Kayıt modundadır)
            if (!_status.isCommentaryActive) ...[
              _topBarButton(
                icon: Icons.person_add,
                label: 'Oyuncu Kayıt Sihirbazı',
                color: Colors.amber,
                onPressed: () {
                  showDialog(
                    context: context,
                    barrierDismissible: false,
                    builder: (ctx) => RegistrationWizardDialog(
                      getStatus: () =>
                          _status, // DİKKAT: Artık anlık okuma fonksiyonu gönderiyoruz
                      getCurrentRoster: () => _roster,
                      onSaveRoster: _saveRosterEntry,
                      onToggleSpiker: _toggleSpiker,
                    ),
                  );
                },
              ),
              const SizedBox(width: 8),
              _topBarButton(
                icon: Icons.mic,
                label: 'Spikeri Başlat',
                color: const Color(0xFF00FF88),
                onPressed: () => _toggleSpiker(true),
              ),
            ] else ...[
              // Spiker aktifse
              Container(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 4,
                ),
                decoration: BoxDecoration(
                  // ignore: deprecated_member_use
                  color: const Color(0xFF00FF88).withOpacity(0.2),
                  borderRadius: BorderRadius.circular(6),
                ),
                child: const Text(
                  '🎙️ SPİKER YAYINDA',
                  style: TextStyle(
                    color: Color(0xFF00FF88),
                    fontSize: 12,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
            ],
            const SizedBox(width: 16),
            _topBarButton(
              icon: Icons.stop,
              label: 'Kapat',
              color: Colors.redAccent,
              onPressed: _stopBackend,
            ),
          ],

          // --- BUTONLAR BURADA BİTİYOR ---
          const Spacer(),
          // Kamera bağlantı uyarısı
          if (_connected && !_status.cameraOk)
            Padding(
              padding: const EdgeInsets.only(right: 10),
              child: Tooltip(
                message:
                    'Kamera bağlantısı kesildi — ayarlardan kaynağı kontrol edin',
                child: Row(
                  children: const [
                    Icon(Icons.videocam_off, color: Colors.orange, size: 16),
                    SizedBox(width: 4),
                    Text(
                      'KAMERA YOK',
                      style: TextStyle(color: Colors.orange, fontSize: 11),
                    ),
                  ],
                ),
              ),
            ),
          // API key uyarısı
          if (_status.geminiError.isNotEmpty)
            Padding(
              padding: const EdgeInsets.only(right: 8),
              child: Tooltip(
                message: 'Gemini hata: ${_status.geminiError}',
                child: const Row(
                  children: [
                    Icon(
                      Icons.smart_toy_outlined,
                      color: Colors.redAccent,
                      size: 16,
                    ),
                    SizedBox(width: 4),
                    Text(
                      'GEMİNİ HATA',
                      style: TextStyle(color: Colors.redAccent, fontSize: 11),
                    ),
                  ],
                ),
              ),
            ),
          if (_geminiKey.isEmpty || _elevenKey.isEmpty)
            Padding(
              padding: const EdgeInsets.only(right: 8),
              child: Tooltip(
                message: 'API key\'ler eksik — ayarlara girin',
                child: InkWell(
                  onTap: _openSettings,
                  child: const Row(
                    children: [
                      Icon(Icons.warning_amber, color: Colors.amber, size: 16),
                      SizedBox(width: 4),
                      Text(
                        'API KEY EKSİK',
                        style: TextStyle(color: Colors.amber, fontSize: 11),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          IconButton(
            icon: const Icon(Icons.settings, color: Colors.grey, size: 20),
            tooltip: 'API Ayarları',
            visualDensity: VisualDensity.compact,
            onPressed: _openSettings,
          ),
          const SizedBox(width: 4),
          Container(
            width: 10,
            height: 10,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: _connected ? const Color(0xFF00FF88) : Colors.red,
            ),
          ),
          const SizedBox(width: 8),
          Text(
            _connected ? 'BAĞLI' : 'BAĞLANTI YOK',
            style: TextStyle(
              color: _connected ? const Color(0xFF00FF88) : Colors.red,
              fontSize: 12,
            ),
          ),
        ],
      ),
    );
  }

  Widget _topBarButton({
    required IconData icon,
    required String label,
    required Color color,
    required VoidCallback onPressed,
  }) {
    return TextButton.icon(
      onPressed: onPressed,
      icon: Icon(icon, size: 18, color: color),
      label: Text(label, style: TextStyle(color: color, fontSize: 13)),
      style: TextButton.styleFrom(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
        side: BorderSide(color: color.withValues(alpha: 0.5)),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(6)),
      ),
    );
  }

  Widget _buildVideoPanel() {
    return Column(
      children: [
        Expanded(
          child: Container(
            margin: const EdgeInsets.all(12),
            decoration: BoxDecoration(
              border: Border.all(color: const Color(0xFF00FF88), width: 2),
              borderRadius: BorderRadius.circular(8),
            ),
            child: ClipRRect(
              borderRadius: BorderRadius.circular(6),
              child: const MjpegStream(url: '$_baseUrl/video'),
            ),
          ),
        ),
        _buildCommentaryBanner(),
        const SizedBox(height: 12),
      ],
    );
  }

  Widget _buildCommentaryBanner() {
    final isSpeaking = _status.isSpeaking;
    final isSuppressed = _status.isSuppressed;
    final needsPlayers =
        _status.isCommentaryActive && _status.namedPlayerCount < 2;

    String text;
    Color bannerColor;
    Color borderColor;
    IconData icon;
    Color iconColor;

    if (needsPlayers) {
      text = '⚠️  En az 2 oyuncu kayıt edilmeli — Oyuncu Kayıt Sihirbazını aç';
      bannerColor = Colors.amber.withValues(alpha: 0.1);
      borderColor = Colors.amber;
      icon = Icons.warning_amber;
      iconColor = Colors.amber;
    } else if (isSuppressed) {
      text = _status.lastCommentary.isNotEmpty ? _status.lastCommentary : '...';
      bannerColor = const Color(0xFF1A1A1A);
      borderColor = const Color(0xFF333333);
      icon = Icons.pause_circle_outline;
      iconColor = Colors.grey;
    } else if (isSpeaking) {
      text = _status.lastCommentary;
      bannerColor = const Color(0xFF00FF88).withValues(alpha: 0.12);
      borderColor = const Color(0xFF00FF88);
      icon = Icons.volume_up;
      iconColor = const Color(0xFF00FF88);
    } else {
      text = _status.lastCommentary.isNotEmpty
          ? _status.lastCommentary
          : 'Henüz yorum yok...';
      bannerColor = const Color(0xFF1A1A1A);
      borderColor = const Color(0xFF333333);
      icon = Icons.volume_off;
      iconColor = Colors.grey;
    }

    return AnimatedContainer(
      duration: const Duration(milliseconds: 300),
      margin: const EdgeInsets.symmetric(horizontal: 12),
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: bannerColor,
        border: Border.all(color: borderColor, width: 1.5),
        borderRadius: BorderRadius.circular(8),
      ),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Icon(icon, color: iconColor, size: 20),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              text,
              style: TextStyle(
                fontSize: 14,
                color: needsPlayers
                    ? Colors.amber
                    : (isSpeaking ? Colors.white : Colors.grey),
                fontStyle: _status.lastCommentary.isEmpty && !needsPlayers
                    ? FontStyle.italic
                    : FontStyle.normal,
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildSidePanel() {
    return DefaultTabController(
      length: 2,
      child: Container(
        color: const Color(0xFF111111),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            _buildStats(),
            const Divider(color: Color(0xFF222222), height: 1),
            const TabBar(
              labelColor: Color(0xFF00FF88),
              unselectedLabelColor: Colors.grey,
              indicatorColor: Color(0xFF00FF88),
              labelStyle: TextStyle(
                fontSize: 11,
                letterSpacing: 1.5,
                fontWeight: FontWeight.bold,
              ),
              tabs: [
                Tab(text: 'GEÇMİŞ'),
                Tab(text: 'LOGLAR'),
              ],
            ),
            const Divider(color: Color(0xFF222222), height: 1),
            Expanded(
              child: TabBarView(children: [_buildHistory(), _buildLogs()]),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildLogs() {
    if (_logs.isEmpty) {
      return const Center(
        child: Text(
          'Henüz log yok',
          style: TextStyle(color: Colors.grey, fontStyle: FontStyle.italic),
        ),
      );
    }
    return ListView.builder(
      reverse: true,
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
      itemCount: _logs.length,
      itemBuilder: (context, index) {
        final line = _logs[_logs.length - 1 - index];
        Color color = Colors.white54;
        if (line.contains('✅') || line.contains('BAŞLAT')) {
          color = const Color(0xFF00FF88);
        }
        if (line.contains('❌') ||
            line.contains('Hata') ||
            line.contains('ERROR')) {
          color = Colors.redAccent;
        }
        if (line.contains('⚠️')) color = Colors.amber;
        return Padding(
          padding: const EdgeInsets.symmetric(vertical: 1),
          child: Text(
            line.trim(),
            style: TextStyle(
              fontSize: 11,
              color: color,
              fontFamily: 'monospace',
            ),
          ),
        );
      },
    );
  }

  Widget _buildStats() {
    final score = _status.score;
    return Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        children: [
          // ─── Skor ────────────────────────────────────────────────────────
          Row(
            children: [
              const Icon(
                Icons.sports_soccer,
                color: Color(0xFF00FF88),
                size: 18,
              ),
              const SizedBox(width: 10),
              const Text(
                'Skor',
                style: TextStyle(color: Colors.grey, fontSize: 13),
              ),
              const Spacer(),
              _scoreButton(Icons.remove, () => _adjustScore(0, -1)),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 6),
                child: Text(
                  '${score[0]}',
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              _scoreButton(Icons.add, () => _adjustScore(0, 1)),
              const Padding(
                padding: EdgeInsets.symmetric(horizontal: 6),
                child: Text(
                  '—',
                  style: TextStyle(color: Colors.grey, fontSize: 16),
                ),
              ),
              _scoreButton(Icons.remove, () => _adjustScore(1, -1)),
              Padding(
                padding: const EdgeInsets.symmetric(horizontal: 6),
                child: Text(
                  '${score[1]}',
                  style: const TextStyle(
                    color: Colors.white,
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ),
              _scoreButton(Icons.add, () => _adjustScore(1, 1)),
            ],
          ),
          const SizedBox(height: 12),
          // ─── Devre ───────────────────────────────────────────────────────
          Row(
            children: [
              const Icon(Icons.flag_outlined, color: Colors.grey, size: 16),
              const SizedBox(width: 8),
              Text(
                '${_status.half}. Devre  •  ${_status.elapsedMinutes} dk',
                style: const TextStyle(color: Colors.grey, fontSize: 12),
              ),
              const Spacer(),
              if (_processRunning)
                TextButton(
                  onPressed: () => _switchHalf(_status.half == 1 ? 2 : 1),
                  style: TextButton.styleFrom(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 10,
                      vertical: 4,
                    ),
                    foregroundColor: const Color(0xFFFFAA00),
                    side: const BorderSide(color: Color(0xFFFFAA00)),
                    minimumSize: Size.zero,
                    tapTargetSize: MaterialTapTargetSize.shrinkWrap,
                  ),
                  child: Text(
                    _status.half == 1 ? '2. Devreye Geç' : '1. Devreye Dön',
                    style: const TextStyle(fontSize: 11),
                  ),
                ),
            ],
          ),
          const SizedBox(height: 10),
          const Divider(color: Color(0xFF222222), height: 1),
          const SizedBox(height: 10),
          _statRow(Icons.people, 'Kişi Sayısı', '${_status.personCount}'),
          const SizedBox(height: 10),
          _statRow(
            Icons.mic_none,
            'Toplam Yorum',
            '${_status.totalCommentaries}',
          ),
          const SizedBox(height: 10),
          // ─── Oyuncu Roster ────────────────────────────────────────────────
          InkWell(
            onTap: _openRoster,
            borderRadius: BorderRadius.circular(6),
            child: Container(
              padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
              decoration: BoxDecoration(
                border: Border.all(color: const Color(0xFF333333)),
                borderRadius: BorderRadius.circular(6),
              ),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const Icon(
                    Icons.badge_outlined,
                    color: Color(0xFF00FF88),
                    size: 15,
                  ),
                  const SizedBox(width: 6),
                  Text(
                    'Oyuncu İsimleri (${_roster.length})',
                    style: const TextStyle(color: Colors.grey, fontSize: 12),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _scoreButton(IconData icon, VoidCallback onPressed) {
    return SizedBox(
      width: 22,
      height: 22,
      child: IconButton(
        padding: EdgeInsets.zero,
        icon: Icon(icon, size: 14, color: const Color(0xFF00FF88)),
        onPressed: onPressed,
        style: IconButton.styleFrom(
          backgroundColor: const Color(0xFF222222),
          shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(4)),
        ),
      ),
    );
  }

  Widget _statRow(IconData icon, String label, String value) {
    return Row(
      children: [
        Icon(icon, color: const Color(0xFF00FF88), size: 18),
        const SizedBox(width: 10),
        Text(label, style: const TextStyle(color: Colors.grey, fontSize: 13)),
        const Spacer(),
        Text(
          value,
          style: const TextStyle(
            color: Colors.white,
            fontSize: 15,
            fontWeight: FontWeight.bold,
          ),
        ),
      ],
    );
  }

  Widget _buildHistory() {
    if (_history.isEmpty) {
      return const Center(
        child: Text(
          'Henüz yorum yapılmadı',
          style: TextStyle(color: Colors.grey, fontStyle: FontStyle.italic),
        ),
      );
    }

    return ListView.separated(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
      itemCount: _history.length,
      separatorBuilder: (_, _) =>
          const Divider(color: Color(0xFF222222), height: 16),
      itemBuilder: (context, index) {
        final num = _history.length - index;
        return Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              '$num',
              style: const TextStyle(
                color: Color(0xFF00FF88),
                fontSize: 11,
                fontWeight: FontWeight.bold,
              ),
            ),
            const SizedBox(width: 8),
            Expanded(
              child: Text(
                _history[index],
                style: const TextStyle(color: Colors.white70, fontSize: 12),
              ),
            ),
          ],
        );
      },
    );
  }
}
